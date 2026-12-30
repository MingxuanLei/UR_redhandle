# -*- coding: utf-8 -*-
"""UR5e 红色手柄工作站 V2.8。--offline 开放本地规划和分析，--preview-only 只开放相机预览。"""
from __future__ import annotations

import sys
from pathlib import Path
import math
import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from GUI_pv_integrated import Workstation as PVWorkstation
from ur_dashboard import DashboardError, SAFE_TO_START, parse_args
import ur_pv
from redhandle_coordinator import HandleCoordinator, feedback
from handle_motion_panel import HandleMotionPanel, capture_choices
from handle_task_panel import TaskPanel, vec
from handle_plan_panel import PlanPanel
from handle_trial_panel import TrialPanel
from handle_force_panel import ForcePanel


class WorkstationCoordinator(HandleCoordinator):
    """连接前可用只读 RTDE 核实 Dashboard，连接后的会话检查沿用原协调器。"""

    def connect_arm(self, host):
        if self.demo or self.ur.connected or self.halt.is_set():
            return False
        self.ur.ip = host.strip()
        return super().connect_arm(self.ur.ip)

    def _connection_status(self):
        status = self.dashboard.submit("status").result()
        if self.demo or self.halt.is_set() or self.dashboard.cancel.is_set():
            raise DashboardError("RTDE 连接已取消。")
        if not (status and status.remote and status.mode == "RUNNING" and status.safety == "NORMAL"):
            raise DashboardError("RTDE 连接中止，请检查远程控制、机器人模式和安全状态。")
        return status

    def check_motion(self, connecting=False):
        if not connecting:
            return super().check_motion()
        status = self._connection_status()
        if not status.program_running:
            return

        # Dashboard.running 与机器人模式是两个独立信号。若 running 为真，
        # 先建立只读接收通道，不能用静止的关节或示教器画面推断程序已停止。
        if ur_pv.rtde_receive is None:
            raise DashboardError("未安装 ur-rtde，无法核实控制器状态。")
        self.log("[RTDE] Dashboard 返回 running=true，正在读取 UR 实时状态。")
        receiver = ur_pv.rtde_receive.RTDEReceiveInterface(self.ur.ip, ur_pv.RTDE_RECEIVE_FREQUENCY_HZ)
        try:
            self._verify_idle(receiver)
        finally:
            receiver.disconnect()
        if self.halt.is_set() or self.dashboard.cancel.is_set():
            raise DashboardError("RTDE 连接已取消。")
        self.log("[RTDE] 已核实程序停止且关节静止，继续建立控制连接。")

    def _verify_idle(self, receiver):
        # 与 SessionArm.finish_script 相同的连续静止条件，另检查运行状态和程序位。
        deadline = time.monotonic() + 2.0
        last = receiver.getTimestamp()
        since = None
        detail = "尚未收到连续反馈"
        while not self.halt.wait(0.025):
            if self.dashboard.cancel.is_set():
                break
            if not receiver.isConnected():
                raise DashboardError("RTDE 接收通道已断开，请重试。")
            if time.monotonic() >= deadline:
                raise DashboardError(f"RTDE 未确认空闲，未接管控制。{detail}")
            stamp = receiver.getTimestamp()
            if not math.isfinite(stamp) or stamp <= last:
                since = None
                detail = "控制器时间戳未更新。"
                continue
            last = stamp
            runtime = receiver.getRuntimeState()
            bits = receiver.getRobotStatus()
            speeds = receiver.getActualQd()
            # UR runtime_state 1 = STOPPED，robot_status_bits 位 1 = 程序运行。
            stopped = runtime == 1 and not (bits & 0b10)
            still = len(speeds) == 6 and all(math.isfinite(v) and abs(v) < 0.005 for v in speeds)
            detail = f"runtime_state={runtime}，程序位={int(bool(bits & 2))}，关节静止={'是' if still else '否'}。"
            if not (stopped and still):
                since = None
                continue
            if since is None:
                since = stamp
            elif stamp - since >= 0.3:
                self._connection_status()
                # Dashboard 查询有延迟，返回后再确认实时通道没有切换到运行状态。
                if (receiver.isConnected() and receiver.getRuntimeState() == 1
                        and not (receiver.getRobotStatus() & 0b10)):
                    return
                raise DashboardError("核实期间 UR 运行状态发生变化，已取消连接。")
        raise DashboardError("RTDE 连接已取消。")


class Workstation(PVWorkstation):
    def __init__(self, args):
        # 只创建一个协调器。复用 GUI_pv 现有控件与集成版 Dashboard 的状态机。
        QMainWindow.__init__(self)
        self._ui_ready = False
        self.locked = bool(args.demo)
        self.offline = bool(getattr(args, "offline", False))
        if self.offline and not self.locked:
            raise ValueError("离线规划必须禁用真实设备。")
        self.setWindowTitle(
            "红色手柄工作站  V2.8   |   UR5e  ·  D435i"
            + (
                "    【离线规划，设备禁用】"
                if self.offline
                else "    【仅预览，设备控制与写入已禁用】" if self.locked else ""
            )
        )
        self.coordinator = WorkstationCoordinator(args)
        self.db = self.coordinator.dashboard
        self.coordinator.log_signal.connect(self.append_log)
        self.coordinator.state_signal.connect(self.set_state)
        self.coordinator.saved.connect(self.teach_saved)
        self.coordinator.save_done.connect(self.buttons)
        self.worker_done.connect(self.on_worker_done)
        self.worker_running = self.pending_stop = self.fault_stop = self.exiting = self.closed = False
        self.job = self.error = ""
        self.close_wait = False
        self._build_ui()
        self._add_dashboard(args)
        self._assemble()
        self._ui_ready = True
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh_status)
        self.timer.start(150)
        self.refresh_status()
        self.set_state("仅预览 · 禁止设备控制、录制和拟合" if self.locked else "等待连接")
        self.append_log("遥操作时可在第二栏预览。回第一栏停止遥操作，确认停稳后再录制。合用不同批次数据前请核实摆放、工具与 TCP。")
        area = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1490, area.width() - 24), min(1020, area.height() - 62))
        if self.offline:
            self.set_state("离线规划与分析 · 设备连接已禁用")
            self.main_tabs.setCurrentIndex(3)
            self.plan.third.hide()
            self.plan.load_example()
        elif self.locked:
            self.main_tabs.setCurrentIndex(1)

    def _build_record_group(self, parent):
        super()._build_record_group(parent)
        box = self.btn_start_record.parentWidget()
        layout = box.layout()
        self.teach_kind = capture_choices(
            "普通示教（可回放）", "A 位夹持（仅参考）", "B 位夹持（仅参考）",
            "普通示教 · 抓取 A（A → B）", "普通示教 · 抓取 B（B → A）",
        )
        layout.insertWidget(0, self.teach_kind)
        self.mark_button = QPushButton("标记稳定夹持")
        self.mark_button.clicked.connect(self.coordinator.mark_grasp)
        layout.insertWidget(2, self.mark_button)
        self.record_hint = layout.itemAt(4).widget()
        self.teach_kind.currentIndexChanged.connect(self.describe_kind)
        self.describe_kind()

    def describe_kind(self):
        index = self.teach_kind.currentIndex()
        grasp = index in (1, 2)
        self.mark_button.setVisible(grasp)
        self.record_hint.setText(
            "夹稳后保持约 1 秒再标记。先保存示教，再松开或结束遥操作。"
            if grasp
            else "从空载张开开始，夹稳后保持至保存。可用于完整任务。" if index >= 3
            else "记录实际关节、夹爪及 TCP 反馈。普通示教用于 PV 回放。"
        )

    def _assemble(self):
        root = self.centralWidget().layout()
        root.setContentsMargins(8, 6, 8, 6)
        root.setSpacing(4)
        dash = root.itemAt(1).widget()
        splitter = root.itemAt(2).widget()
        scroll = splitter.widget(0)
        form = scroll.takeWidget()
        self.control_area = QWidget()
        form_layout = QVBoxLayout(self.control_area)
        form_layout.setContentsMargins(4, 4, 4, 4)
        form_layout.addWidget(dash)
        form_layout.addWidget(form)
        form_layout.addStretch()
        scroll.setWidget(self.control_area)
        scroll.setFrameShape(scroll.Shape.NoFrame)
        scroll.setMinimumHeight(140)
        self.log_box.setParent(None)
        self.log_box.setMaximumHeight(240)
        self.log_box.setMinimumHeight(0)
        self.log_box.setPlaceholderText("运行日志")
        splitter.setCollapsible(0, False)
        splitter.setSizes([600, 165])
        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 1)
        self.status_tabs.setMinimumHeight(92)
        self.tcp_live = QLabel()
        self.tcp_live.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.tcp_live.setContentsMargins(12, 5, 5, 4)
        self.status_tabs.addTab(self.tcp_live, "TCP / 速度 / 六维力")
        self.tcp_offset = QLineEdit()
        self.tcp_offset.setPlaceholderText("可选，x y z rx ry rz（m / rad），留空记为未知")
        tcp_box = QWidget()
        tcp_layout = QVBoxLayout(tcp_box)
        tcp_layout.addWidget(QLabel("当前工具相对法兰的 TCP 偏置（只随示教保存，不会设置或修改控制器）"))
        tcp_layout.addWidget(self.tcp_offset)
        tcp_layout.addStretch()
        self.status_tabs.addTab(tcp_box, "TCP 偏置备注")
        self.state_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.btn_safe_stop.setText("停止控制并释放设备")
        self.device_hint = QLabel()
        self.device_hint.setWordWrap(True)
        self.btn_master_init.parentWidget().layout().addWidget(self.device_hint, 5, 0, 1, 2)
        self._program_busy = False
        self.btn_load_replay.setText("加载普通示教 .npz")
        self.btn_start_replay.setText("开始普通示教回放")
        note = self.btn_start_replay.parentWidget().layout().itemAtPosition(8, 0).widget()
        note.setToolTip(note.text())
        note.setText("回放会先移至轨迹起点并对齐主端。确认人工接管后进入绝对关节角遥操作。")
        dash.setTitle("UR5e 电源与通信" if not self.locked else "仅预览 · 控制禁用")
        self.main_tabs = QTabWidget()
        self.main_tabs.addTab(splitter, "遥操作 / 示教记录 / PV 回放")
        self.vision = HandleMotionPanel(self.locked)
        self.vision.setStyleSheet("")
        self.vision.opts.robot_ip = self.ip_edit.text()
        self.vision.set_state("idle")
        self.ip_edit.textChanged.connect(self.sync_ip)
        self.main_tabs.addTab(self.vision, "手柄采集 / 三维拟合")
        self.task = TaskPanel(self.locked)
        # Qt 会跟随标签页切换其直接子页的 enabled 状态，独立容器保留只读锁定。
        task_page = QWidget()
        task_layout = QVBoxLayout(task_page)
        task_layout.setContentsMargins(0, 0, 0, 0)
        task_layout.addWidget(self.task)
        self.main_tabs.addTab(task_page, "实验数据 / 任务管理")
        self.plan = PlanPanel(lambda start: (dict(self.task.paths), self.task.ends[start].text().strip() or None))
        self.plan.log_signal.connect(self.append_log)
        self.plan.activity.connect(self.buttons)
        self.main_tabs.addTab(self.plan, "轨迹生成 / 离线验证")
        self.trial = TrialPanel(self)
        self.main_tabs.addTab(self.trial, "任务回放 / 六维力记录")
        self.force = ForcePanel()
        self.force.activity.connect(self.buttons)
        self.force.log.connect(self.append_log)
        self.main_tabs.addTab(self.force, "六维力离线分析")
        self.task.log_signal.connect(self.append_log)
        self.task.task_loaded.connect(self.clear_loaded_plans)
        self.vision.log_signal.connect(self.append_log)
        self.vision.inputs_changed.connect(self.clear_candidate)
        self.vision.model_ready.connect(lambda path: self.task.assign("model", path))
        self.vision.activity.connect(self.vision_changed)
        self.camera_label = QLabel("相机未开启")
        self.log_toggle = QPushButton("隐藏日志")
        self.log_toggle.setCheckable(True)
        self.log_toggle.toggled.connect(self.toggle_log)
        bar = QHBoxLayout()
        bar.addWidget(self.state_label, 1)
        for w in (
            self.camera_label,
            self.log_toggle,
        ):
            bar.addWidget(w)
        root.insertLayout(0, bar)
        root.insertWidget(1, self.connection_label)
        bottom = QSplitter(Qt.Vertical)
        bottom.addWidget(self.main_tabs)
        bottom.addWidget(self.log_box)
        bottom.setCollapsible(0, False)
        bottom.setStretchFactor(0, 9)
        bottom.setStretchFactor(1, 1)
        bottom.setSizes([840, 85])
        root.addWidget(bottom, 1)
        self.control_area.setEnabled(not self.locked)
        if self.locked:
            self.status_tabs.setTabEnabled(self.status_tabs.indexOf(tcp_box), False)

    def sync_ip(self, host):
        if not self.vision.worker:
            self.vision.opts.robot_ip = host.strip() or None
            self.vision.set_state("idle")

    def clear_candidate(self):
        if "model" in self.task.paths:
            self.task.assign("model", "")
            self.append_log("[实验] 拟合输入已更换，上一份模型已从实验选择移除。原始文件保留。")

    def toggle_log(self, hidden):
        self.log_box.setVisible(not hidden)
        self.log_toggle.setText("显示日志" if hidden else "隐藏日志")

    def clear_loaded_plans(self):
        """打开其他实验时清除旧计划与回放，保留独立的视觉选区及采集目录。"""
        self.trial.clear()
        self.plan.assign(None, None)
        self.coordinator.loaded_trajectory = self.coordinator.loaded_trajectory_path = None
        self.record_file_label.setText("当前示教文件：-")

    def vision_changed(self):
        self.buttons()
        if self.close_wait and self.vision.worker is None:
            self.close_wait = False
            QTimer.singleShot(0, self.close)

    def camera_busy(self):
        return bool(self.vision.worker or self.vision.proc or self.vision.state != "idle")

    def _connection_block_reason(self, status):
        """允许发起设备连接。能否获得 RTDE 控制权由后台单独核实。"""
        c = self.coordinator
        if self.locked or c.demo:
            return "当前模式已禁用设备控制。"
        if self.closed or self.exiting or self.pending_stop or c.halt.is_set():
            return "正在停止或退出，请检查设备释放状态。"
        if not status:
            return "请连接 Dashboard。" if self.db.controller is None else "Dashboard 状态已过期，请刷新。"
        if status.safety != "NORMAL":
            return f"安全状态为 {status.safety}，请在现场检查。"
        if not status.remote:
            return "当前为本地控制，请检查示教器的控制模式。"
        if status.mode != "RUNNING":
            return f"当前为 {status.mode}，需等待 UR5e 进入 RUNNING。"
        if c.ur.connected and not c.ready(status):
            return "当前 RTDE 会话未确认，请检查连接。"
        return ""

    def _update_device_hint(self, status, reason):
        c = self.coordinator
        occupied = bool(status and status.program_running and not c.ur.connected)
        if occupied and not self._program_busy and not self.worker_running:
            self.append_log("[RTDE] 可直接点击连接，工作站会自动核实 UR 实时状态。")
        if not self.worker_running:
            self._program_busy = occupied
        if reason:
            hint = reason
        elif self.job == "主端初始化":
            hint = "正在初始化主端 CAN 和 7 个电机…"
        elif self.job == "连接UR5e":
            hint = "正在确认 RTDE 会话…"
        elif self.job == "连接夹爪":
            hint = "正在等待夹爪反馈…"
        elif not c.ur.connected:
            hint = "主端已初始化，请点击“连接 UR5e RTDE”。" if c.master.initialized else "请先初始化主端，再连接 UR5e RTDE。"
            if occupied:
                hint += "连接时自动核实程序状态。"
        elif not c.master.initialized:
            hint = "RTDE 已连接，可初始化主端。"
        elif not c.gripper.connected:
            hint = "主端和 RTDE 已就绪，可连接末端夹爪。"
        else:
            hint = "设备已连接，可读取关节角并进入准备模式。"
        if hint != self.device_hint.text():
            self.device_hint.setText(hint)
            self.device_hint.setStyleSheet("font-weight:bold;" if reason and status else "")
            self.btn_ur_connect.setToolTip(hint)

    def _sync_capture(self, free, planning):
        c, v = self.coordinator, self.vision
        reason = ""
        if self.locked:
            reason = "仅预览模式"
        elif c.teleop_running:
            reason = "遥操作中，仅可预览。请回第一栏停止遥操作，等机械臂停稳。"
        elif not free or planning or self.pending_stop:
            reason = "等待控制、示教或后台任务结束"
        elif c.devices and (v.opts.camera_only or v.opts.tcp_pose is not None):
            reason = "设备已连接，请关闭预览，在设置中选择实时 UR。"
        elif c.ur.connected:
            if not c.ready(self.db.fresh()):
                reason = "请检查第一栏 UR 连接及运行状态"
            elif v.ip and v.ip != c.ur.ip:
                reason = "UR 地址与第一栏不一致，请关闭预览并核实设置。"
        v.sync_control(reason, free and not planning, c.ur.connected and not reason)

    def _update_control_buttons(self, idle, free, preview_free=False):
        # 按同一次 Dashboard 快照决定按钮状态。先调用父类 buttons() 再重新启用
        # 主端按钮会在每次定时刷新时取消尚未松开的鼠标点击。
        c, s = self.coordinator, self.db.fresh()
        connected = self.db.controller is not None
        edit = free and not connected and not c.devices
        for widget in (self.ip_edit, self.port, self.connect_btn):
            widget.setEnabled(edit)
        self.disconnect_btn.setEnabled(free and connected and not c.devices)
        self.refresh_btn.setEnabled(free and connected)
        power = bool(free and s and s.remote and not c.devices and not s.program_running
                     and s.safety in SAFE_TO_START)
        self.confirm.setEnabled(power)
        self.on_btn.setEnabled(power and self.confirm.isChecked() and s.mode == "POWER_OFF")
        self.start_btn.setEnabled(power and self.confirm.isChecked() and s.mode in ("POWER_OFF", "IDLE"))
        self.off_btn.setEnabled(not self.camera_busy() and self.can_power_off())
        self.cancel_btn.setEnabled(self.job in ("connect", "power_on", "startup", "下电", "下电退出")
                                   and not self.db.cancel.is_set())

        reason = self._connection_block_reason(s)
        self.btn_master_init.setEnabled(free and not reason and not c.master.initialized)
        self.btn_master_init.setToolTip(reason or "仅初始化主端 CAN 并使能 7 个电机，不向 UR5e 发送运动指令。")
        self._update_device_hint(s, reason)
        hardware = (free or preview_free) and not c.demo
        ready = hardware and c.ready(s)
        self.btn_ur_connect.setEnabled(hardware and not c.ur.connected and not reason)
        self.btn_gripper_connect.setEnabled(ready and not c.gripper.connected)
        self.btn_read_ur.setEnabled(ready)
        self.btn_prepare.setEnabled(ready and c.master.initialized)
        paired = ready and c.master.initialized and c.gripper.feedback_is_fresh()
        self.btn_start_teleop.setEnabled(paired and c.preparation_done)
        self.btn_stop_teleop.setEnabled(idle and c.teleop_running)
        self.btn_start_record.setEnabled(not self.camera_busy() and idle and c.teleop_running
                                         and not c.recording and not c.saving and c.ready(s))
        self.btn_stop_record.setEnabled(idle and c.recording)
        self.btn_load_replay.setEnabled(free)
        self.btn_start_replay.setEnabled(free and paired and c.loaded_trajectory is not None)
        self.btn_stop_replay.setEnabled(idle and c.replay_running)
        self.takeover_check.setEnabled(free)
        self.btn_safe_stop.setEnabled(
            not self.closed and not self.pending_stop and not self.locked
            and self.job not in ("释放设备", "退出", "下电", "下电退出", "关闭通信")
            and (c.devices or self.worker_running or c.halt.is_set())
        )

    def buttons(self):
        # 构建控件时也可能触发信号。仅在界面尚未组装完成时跳过刷新。
        if not self._ui_ready:
            return
        c = self.coordinator
        busy = self.camera_busy()
        idle = not (self.exiting or self.worker_running or c.halt.is_set())
        free = idle and not c.active and not c.saving
        can_switch = free and not c.devices
        analyzing = self.force.job is not None
        planning = self.plan.job is not None or self.trial.loading or analyzing
        self.main_tabs.setTabEnabled(5, analyzing or (
            can_switch and not busy and not planning and (self.offline or not self.locked)))
        self.main_tabs.setTabToolTip(5, "只读本地日志。请先关闭相机、释放设备，或以 --offline 启动。")
        testing = self.worker_running and self.job in (self.trial.job, self.trial.static.job)
        # During teleoperation the fifth tab is a monitor only. TrialPanel keeps
        # playback, zeroing and recording locked while the coordinator is active.
        monitor = (idle and c.teleop_running and not c.replay_running and not planning
                   and not self.locked and (not busy or self.vision.previewing))
        self.main_tabs.setTabEnabled(4, monitor or testing or self.job == self.trial.static.gap_job or self.trial.loading or (
            free and not planning and not busy and (not self.locked or self.offline)))
        self.trial.refresh()
        self._sync_capture(free, planning)
        # 相机启动、关闭或录制时仍保留停止入口，单独限制会发起运动的按钮。
        self.control_area.setEnabled(not self.locked and not planning)
        self._update_control_buttons(idle, free and not busy and not planning,
                                     free and self.vision.previewing and not planning)
        self.main_tabs.setTabEnabled(0, not planning and not self.offline and not testing)
        vision_access = (free or busy or c.teleop_running) and not (
            self.offline or testing or planning or c.replay_running or self.exiting)
        self.main_tabs.setTabEnabled(1, vision_access)
        self.main_tabs.setTabEnabled(2, can_switch and not busy and not planning and not self.offline)
        self.main_tabs.setTabEnabled(3, can_switch and not busy and not self.trial.loading
                                    and not analyzing and (self.offline or not self.locked))
        self.main_tabs.setTabToolTip(
            3,
            (
                "仅预览模式不可规划，请使用 --offline"
                if self.locked and not self.offline
                else (
                    "先关闭相机并释放控制设备" if busy or not can_switch else "仅读取本地数据，不控制设备"
                )
            ),
        )
        self.main_tabs.setTabToolTip(
            1, "遥操作时可预览，回第一栏停止遥操作并确认停稳后录制。" if not self.locked else
            "离线规划模式已关闭采集页" if self.offline else "仅相机预览，禁止录制与拟合"
        )
        self.main_tabs.setTabToolTip(
            2, "请先关闭相机、等待拟合结束并释放设备" if busy or not can_switch else ""
        )
        self.tcp_offset.setEnabled(not self.locked and not c.recording and not c.saving)
        self.teach_kind.setEnabled(not c.recording and not c.saving)
        self.mark_button.setEnabled(c.recording and not self.worker_running)
        if self.vision.proc:
            status = "正在拟合"
        elif busy:
            status = {
                "preview": "相机预览",
                "ready": "可录制" if self.vision.record.isEnabled() else "相机预览",
                "recording": "正在录制",
                "saving": "正在保存",
                "closing": "相机关闭中",
            }.get(self.vision.state, "相机使用中")
        else:
            status = "相机未开启"
        self.camera_label.setText(status)
        if busy and c.teleop_running:
            self.camera_label.setText(status + "  ·  遥操作中")

    def refresh_status(self):
        super().refresh_status()
        self.summary.setStyleSheet("")
        session = self.trial.session
        if session and session.stage=="manual":
            mode = ("撤离示教中" if session.record_trajectory else
                    "仅六维力" if session.logging else "停止")
            self.connection_label.setText(self.connection_label.text().replace("记录：停止", "记录：" + mode))
        c = self.coordinator
        if c.ur.connected and (not self.worker_running or self.job == self.trial.static.gap_job) and not c.halt.is_set():
            stamp, _, qd, pose, speed, force = feedback(c.ur.rtde_r)
            self.trial.static.preview(stamp, pose, qd, speed)
            self.tcp_live.setText(
                f"控制器时间 {stamp:.3f} s     缺失值显示为 nan\n"
                f"TCP 位姿（m / rad）    {vec(pose,5)}\n"
                f"TCP 速度（m/s / rad/s）    {vec(speed)}\n"
                f"六维力（N / N·m）    {vec(force,2)}"
            )
        else:
            if not (self.worker_running and self.job == self.trial.static.job):
                self.trial.static.clear_preview()
            self.tcp_live.setText("等待遥操作侧 RTDE 接收数据。")
        if self.trial.experiment.currentIndex() and not self.trial.zero_guide.isHidden():
            self.trial.zero_guide.update_values()
        if c.loaded_trajectory_path:
            self.record_file_label.setText("普通回放文件：" + Path(c.loaded_trajectory_path).name)
        if c.recording:
            self.record_file_label.setText(
                f"已记录 {len(c.record_frames)} 帧"
                + (f"    标记 {c.marker:.2f} s" if c.marker is not None else "")
            )
        elif c.saving:
            self.record_file_label.setText("正在保存示教…")

    def start_recording_now(self):
        if self.locked or self.camera_busy() or not self.btn_start_record.isEnabled():
            return
        try:
            raw = self.tcp_offset.text().strip().replace(",", " ").replace("，", " ")
            offset = [float(x) for x in raw.split()] if raw else None
            if offset is not None and (len(offset) != 6 or not all(map(math.isfinite, offset))):
                raise ValueError("请输入 6 个有限数值（m / rad），未知可留空。")
        except ValueError as exc:
            QMessageBox.warning(self, "TCP 偏置备注有误", str(exc))
            return
        index = self.teach_kind.currentIndex()
        kind = ("ordinary", "A", "B", "ordinary", "ordinary")[index]
        state = {3: "A", 4: "B"}.get(index, "")
        if not self.coordinator.begin_teach(kind, manual_offset=offset, grasp_state=state):
            self.append_log("[示教] 请检查遥操作及记录状态。")
        self.refresh_status()

    def stop_recording_now(self):
        if self.coordinator.stop_recording(save=True, explicit=True):
            self.set_state("遥操作中 · 正在保存示教")
        self.refresh_status()

    def teach_saved(self, kind, path, interrupted):
        self.record_file_label.setText("已保存：" + Path(path).name)
        if interrupted:
            self.append_log("[示教] 非正常结束，文件保留供排查，未加入实验或回放。")
        elif kind in ("A", "B"):
            self.task.assign(kind, path)
        elif kind == "ordinary" and self.coordinator.grasp_state:
            self.task.assign(self.coordinator.grasp_state, path)
        if self.coordinator.teleop_running and not self.coordinator.halt.is_set():
            self.set_state("遥操作中 · 示教已保存")

    def start_replay_async(self):
        if self.locked or self.camera_busy() or not self.btn_start_replay.isEnabled():
            return
        path = self.coordinator.loaded_trajectory_path
        if not path:
            return
        if (
            QMessageBox.question(
                self,
                "确认普通示教回放",
                f"{path}\n回放会移动 UR5e、主端和夹爪。请确认起点与整段路径可用，"
                "且旧文件确实是普通示教。夹持参考请在实验数据页加载。继续吗？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            == QMessageBox.Yes
        ):
            if self.btn_start_replay.isEnabled() and path == self.coordinator.loaded_trajectory_path:
                super().start_replay_async()

    def run_async(self, label, func):
        if self.locked:
            return
        if self.camera_busy():
            stopping = label in ("停止遥操作", "停止示教回放", "释放设备", "异常停止", "关闭通信", "退出")
            preview_actions = {"连接UR5e": self.btn_ur_connect, "连接夹爪": self.btn_gripper_connect,
                               "准备模式": self.btn_prepare, "启动遥操作": self.btn_start_teleop}
            if not stopping and not (self.vision.previewing and label in preview_actions
                                     and preview_actions[label].isEnabled()):
                self.append_log("当前采集或拟合状态不支持此操作，请等待完成或关闭预览。")
                return
        if label == "主端初始化":
            if not self.btn_master_init.isEnabled():
                return

            def initialize_master():
                # 在工作线程重新读状态，防止点击时使用过期的界面快照。
                reason = self._connection_block_reason(self.db.submit("status").result())
                if reason:
                    raise RuntimeError(reason)
                return func()

            return super().run_async(label, initialize_master)
        super().run_async(label, func)

    def closeEvent(self, event):
        if self.worker_running and self.job == self.trial.static.job:
            self.trial.static.cancel()
            self.append_log("正在停止独立采集，保存完成后请再次关闭。")
            event.ignore()
            return
        if self.force.job is not None:
            self.append_log("请等待六维力分析或导出完成后再退出。")
            event.ignore()
            return
        if self.trial.loading or (self.worker_running and self.job == self.trial.job):
            if not self.trial.loading:
                self.trial.cancel_job()
            event.ignore()
            return
        if self.plan.job is not None:
            self.append_log("请等待本地规划或保存完成后再退出。")
            event.ignore()
            return
        if self.closed:
            if self.coordinator.saving:
                event.ignore()
                QTimer.singleShot(150, self.close)
                return
            return super().closeEvent(event)
        v = self.vision
        if v.proc or v.state in ("arming", "recording", "saving") or self.coordinator.saving:
            self.append_log("请先停止录制并等待保存或拟合完成，再关闭。")
            event.ignore()
            return
        if v.worker:
            event.ignore()
            self.close_wait = True
            v.set_state("closing")
            v.worker.quit_requested.set()
            return
        if self.locked or (
            not self.coordinator.devices
            and not self.db.controller
            and not self.worker_running
            and not self.exiting
            and not self.coordinator.halt.is_set()
        ):
            self.timer.stop()
            self.quit_dashboard()
            self.closed = True
            event.accept()
            return
        super().closeEvent(event)


def main():
    argv = sys.argv[1:]
    preview = "--preview-only" in argv
    offline = "--offline" in argv
    if offline and (preview or "--demo" in argv):
        raise SystemExit("请单独使用 --offline 或 --preview-only。")
    args = parse_args([x for x in argv if x not in ("--preview-only", "--offline")])
    args.offline = offline
    args.demo = offline or preview or args.demo
    if not 1 <= args.port <= 65535:
        raise SystemExit("端口范围为 1～65535")
    app = QApplication(sys.argv[:1])
    station = Workstation(args)
    station.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
