"""Static sampling and isolated gripper adjustment. No arm motion commands."""
import re
import threading
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QComboBox, QFileDialog, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
                               QLineEdit, QMessageBox, QPushButton, QSpinBox, QVBoxLayout)

from handle_static import PosePreview, references, angle_difference, collect, check_name, QD_LIMIT
from handle_trial import save
from redhandle_coordinator import feedback
import ur_pv


def adjust_opening(c, target, expected, *, timeout=8.):
    """Issue one gripper target. Only read the UR receiver, never command the arm."""
    if not (0 <= target <= 1 and 0 <= expected <= 1):
        raise ValueError("开度必须在 0 到 1 之间。")
    receiver, grip = c.ur.rtde_r, c.gripper
    device = grip.gripper

    def check():
        if (c.demo or c.active or c.saving or c.halt.is_set() or not c.ur.connected
                or receiver is None or c.ur.rtde_r is not receiver or not receiver.isConnected()
                or not c.ready(c.dashboard.fresh()) or receiver.getRobotMode() != 7
                or receiver.getSafetyMode() != 1):
            raise RuntimeError("请确认 RTDE 会话正常、已停止遥操作和回放。")
        if (device is None or grip.gripper is not device or not grip.feedback_is_fresh()
                or time.monotonic() - grip.last_feedback_time > .3):
            raise RuntimeError("夹爪反馈中断或连接变化。")
        gap = grip.get_actual_opening()
        if gap is None or not 0 <= gap <= 1:
            raise RuntimeError("夹爪实际开度无效。")
        return gap

    check()
    c.check_motion()
    deadline = time.monotonic() + 1.
    start = previous = sent = stable = None
    q0 = None
    while time.monotonic() < deadline:
        gap = check()
        stamp, q, qd, _, speed, _ = feedback(receiver)
        if np.isfinite(stamp):
            if previous is not None and (stamp < previous or stamp - previous > .3):
                raise RuntimeError("UR 反馈时间异常，请核实现场状态。")
            if stamp != previous:
                previous = stamp
                if q0 is None:
                    start, q0 = stamp, np.asarray(q)
                if (not np.isfinite([*q, *qd, *speed]).all() or max(map(abs, qd)) > QD_LIMIT
                        or np.linalg.norm(speed[:3]) > .001 or np.linalg.norm(speed[3:]) > .01
                        or np.max(np.abs(np.asarray(q) - q0)) > .001):
                    raise RuntimeError("UR 六轴未保持静止，请检查机械臂。")
                if sent is None:
                    if abs(gap - expected) > .01:
                        raise RuntimeError("确认后开度发生变化，请重新核对。")
                    if stamp - start >= .2:
                        if abs(check() - expected) > .01:
                            raise RuntimeError("夹爪开度不稳定，未发送目标。")
                        if c.halt.is_set() or not grip.command_opening(target):
                            raise RuntimeError("夹爪目标未确认。")
                        sent = time.monotonic()
                        deadline = sent + timeout
                elif grip.last_feedback_time > sent:
                    if abs(gap - target) > .005:
                        stable = None
                    elif stable is None:
                        stable = grip.last_feedback_time
                    elif grip.last_feedback_time - stable >= .3:
                        c.log(f"[独立夹爪] 设定 {target:.4f}，实际 {gap:.4f}，已到位。")
                        return True
        time.sleep(.02)
    if sent is None:
        raise RuntimeError("未取得连续静止反馈，未发送开度。")
    raise RuntimeError(f"未确认到位，设定 {target:.4f}，实际 {gap:.4f}。请检查夹爪，勿直接重试。")


def acquire(c, config, root, stop, notify):
    if c.demo or c.active or c.saving or c.halt.is_set() or stop.is_set():
        return False
    owned = config["receiver"] == "receive_only"
    if owned:
        if config.get("zero_ft"):
            raise RuntimeError("只读连接不能清零，请在第一栏连接 UR5e RTDE。")
        if c.ur.connected:
            raise RuntimeError("设备连接发生变化，请重新开始。")
        if ur_pv.rtde_receive is None:
            raise RuntimeError("当前 Python 环境缺少 rtde_receive。")
        receiver = ur_pv.rtde_receive.RTDEReceiveInterface(
            config["ip"], ur_pv.RTDE_RECEIVE_FREQUENCY_HZ)
    else:
        if not c.ur.connected or c.ur.ip != config["ip"] or not c.ready(c.dashboard.fresh()):
            raise RuntimeError("已有 RTDE 连接状态异常，请检查第一栏。")
        receiver = c.ur.rtde_r

    def opening():
        return c.gripper.get_actual_opening() if c.gripper.feedback_is_fresh() else None

    try:
        if config.get("zero_ft"):
            from handle_ft_zero import zero_before_recording
            config["ft_zero"] = zero_before_recording(c, stop, lambda msg: notify("zero", msg))
        control = None if owned else getattr(c.ur, "rtde_c", None)

        def allowed():
            return (not c.active and not c.saving and c.ur.connected and c.ur.rtde_c is control
                    and c.ur.rtde_r is receiver and c.ready(c.dashboard.fresh()))

        return collect(receiver, config=config, root=root, stop=stop, abort=c.halt,
                       control=control, allowed=allowed,
                       feedback=feedback, opening=opening, save=save, notify=notify)
    finally:
        if owned:
            receiver.disconnect()


class StaticPanel(QGroupBox):
    message = Signal(str, object)
    job = "静止空载采集"
    gap_job = "独立调整夹爪"

    def __init__(self, trial):
        super().__init__("3. 独立采集 · 静止空载")
        self.trial = trial
        self.w = trial.w
        self.stop = threading.Event()
        self.message.connect(self.receive)
        layout = QVBoxLayout(self)

        def row(*widgets):
            line = QHBoxLayout()
            for widget in widgets:
                line.addWidget(widget)
            layout.addLayout(line)

        self.name = QLineEdit("S01")
        self.name.setMaxLength(36)
        self.duration = QSpinBox()
        self.duration.setRange(1,600)
        self.duration.setValue(30)
        self.duration.setSuffix(" s")
        self.note = QLineEdit()
        self.note.setMaxLength(200)
        self.note.setPlaceholderText("选填 · 开度、TCP 设置、负载或清零备注")
        row(QLabel("实验名"), self.name, QLabel("时长"), self.duration)
        layout.addWidget(self.note)
        self.refs = QComboBox()
        self.refs.addItem("不指定参考姿态")
        self.pick = QPushButton("选择参考日志…")
        self.pick.setToolTip("从 trial.npz 提取五个实测朝向和开度。仅对照，不移动设备。")
        self.pick.clicked.connect(self.choose)
        self.refs.currentIndexChanged.connect(self.update_reference)
        row(self.pick, self.refs)
        self.monitor = PosePreview()
        self.target = QLabel()
        self.actual = QLabel()
        self.target_opening = QLabel()
        self.actual_opening = QLabel()
        self.comparison = QLabel()
        grid = QGridLayout()
        grid.setColumnStretch(0, 1)
        for i, (pose, gap) in enumerate(((self.target, self.target_opening),
                                        (self.actual, self.actual_opening))):
            pose.setWordWrap(True)
            grid.addWidget(pose, i, 0)
            grid.addWidget(gap, i, 1)
        self.comparison.setWordWrap(True)
        grid.addWidget(self.comparison, 2, 0, 1, 2)
        layout.addLayout(grid)
        self.gap_edit = QLineEdit()
        self.gap_edit.setPlaceholderText("0 闭合 ~ 1 张开，例如 0.185")
        self.gap_button = QPushButton("调整夹爪")
        self.gap_button.setAutoDefault(False)
        self.gap_button.setToolTip("需要已连接的 RTDE 和夹爪、停止遥操作并停稳。开度 0～1，最多四位小数。")
        self.gap_button.clicked.connect(self.adjust)
        self.gap_edit.textChanged.connect(lambda _: trial.refresh())
        self.gap_edit.setToolTip("仅点击调整并确认后才发送。参考日志不会自动修改设定开度。")
        row(QLabel("设定开度"), self.gap_edit, self.gap_button)
        self.comparison.setToolTip("仅比较 TCP 朝向。静止依据最近约 1 秒的抽样反馈，不能判断是否空载。")
        self.clear_preview()
        self.start = QPushButton("开始独立采集")
        self.finish = QPushButton("停止采集并保存")
        self.start.clicked.connect(self.begin)
        self.finish.clicked.connect(self.cancel)
        row(self.start, self.finish)
        self.hint = QLabel()
        self.live = QLabel("Fx / Fy / Fz (N)     —\nMx / My / Mz (N·m)     —")
        for widget in (self.hint, self.live):
            widget.setWordWrap(True)
            layout.addWidget(widget)

    def choose(self):
        # Open the native picker without blocking the workstation's feedback timer.
        dialog = QFileDialog(self, "选择参考日志", self.trial.directory.text(), "回放记录 (trial.npz)")
        dialog.setFileMode(QFileDialog.FileMode.ExistingFile)
        dialog.fileSelected.connect(self.load_reference)
        dialog.finished.connect(dialog.deleteLater)
        dialog.open()

    def load_reference(self, file):
        if not file:
            return
        try:
            items = references(file)
        except Exception as exc:
            QMessageBox.warning(self, "无法提取参考姿态", str(exc))
            return
        self.refs.clear()
        self.refs.addItem("不指定参考姿态")
        for item in items:
            self.refs.addItem(f'{item["label"]} · 进度 {item["progress_deg"]:.1f}°', item)
        self.refs.setCurrentIndex(1)
        self.refs.setToolTip(file)

    def update_reference(self):
        ref = self.refs.currentData()
        if ref:
            self.name.setText(ref["label"])
        self.show_comparison()

    def show_comparison(self):
        ref = self.refs.currentData()
        target = ref["rotvec_rad"] if ref else None

        def vector(angles):
            return "—" if angles is None else "   ".join(f"{x:.4f}" for x in angles)

        def opening(value):
            return "—" if value is None else f"{value:.4f}"

        self.target.setText("目标朝向 (rad)    " + vector(target))
        self.actual.setText("当前朝向 (rad)    " + vector(self.current_pose))
        self.target_opening.setText("目标开度  " + opening(ref.get("opening") if ref else None))
        self.actual_opening.setText("实际开度  " + opening(self.current_gap))
        delta = "—"
        if target is not None and self.current_pose is not None:
            delta = f"{angle_difference(target, self.current_pose):.2f}°"
        self.comparison.setText(f"姿态偏差  {delta}      静止状态  {self.motion}")

    def clear_preview(self):
        self.monitor.reset()
        self.current_tcp = self.current_pose = self.current_gap = None
        self.motion = "等待 RTDE"
        self.show_comparison()

    def preview(self, stamp, pose, qd, speed, *, sample=None):
        if sample is None:
            claw = self.trial.c.gripper
            gap = claw.get_actual_opening() if claw.feedback_is_fresh() else None
        else:
            gap = sample["opening"]
        self.current_gap = gap if gap is not None and 0 <= gap <= 1 else None
        self.motion = self.monitor.update(stamp, pose, qd, speed, self.current_gap, time.monotonic())
        self.current_tcp = list(pose) if self.motion not in ("反馈无效", "反馈未更新") else None
        self.current_pose = self.current_tcp[3:] if self.current_tcp is not None else None
        self.show_comparison()

    def requested_opening(self):
        text = self.gap_edit.text().strip()
        if not re.fullmatch(r"(?:0|1)(?:\.[0-9]{1,4})?|\.[0-9]{1,4}", text):
            return None
        value = float(text)
        return value if 0 <= value <= 1 else None

    def adjust(self):
        w, c = self.w, self.trial.c
        self.trial.refresh()
        if not self.gap_button.isEnabled():
            return
        target, expected = self.requested_opening(), self.current_gap
        if QMessageBox.question(self, "确认单独调整夹爪",
                f"夹爪开度 {expected:.4f} → {target:.4f}。只发送夹爪目标。\n"
                "请确认夹爪空载、无接触，手和物体均已离开夹指行程。是否执行？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        self.trial.refresh()
        if not self.gap_button.isEnabled() or target != self.requested_opening():
            w.append_log("[独立夹爪] 状态已变化，未发送指令。")
            return
        self.clear_preview()
        w.run_async(self.gap_job, lambda: adjust_opening(c, target, expected))

    def refresh(self, free):
        w = self.w
        busy = w.worker_running and w.job == self.job
        available = free and not w.locked and not getattr(getattr(w, "force", None), "job", None)
        adjusting = self.trial.c.teleop_running and not w.worker_running and not w.exiting
        for widget in (self.name, self.duration, self.note):
            widget.setEnabled(free)
        for widget in (self.pick, self.refs):
            widget.setEnabled(free or adjusting)
        c = self.trial.c
        self.gap_edit.setEnabled(free and not w.locked)
        ready = (available and not c.demo and not w.closed and not w.pending_stop
                 and c.ur.connected and c.ready(w.db.fresh()) and c.gripper.feedback_is_fresh()
                 and self.current_gap is not None and self.motion == "已静止"
                 and self.monitor.last_host is not None and time.monotonic() - self.monitor.last_host < .5)
        self.gap_button.setEnabled(ready and self.requested_opening() is not None)
        zero = self.trial.zero_ft.isChecked()
        self.start.setEnabled(available and (not zero or self.trial.c.ur.connected))
        self.finish.setEnabled(busy and not self.stop.is_set())
        if w.worker_running and w.job == self.gap_job:
            self.hint.setText("正在核对六轴静止和夹爪到位反馈，请勿接触夹指。")
        elif not busy:
            if adjusting:
                self.hint.setText("遥操作中，仅对照。回第一栏停止遥操作，确认停稳、空载后再采集。")
                return
            text = ("复用已连接 RTDE 接收端" if c.ur.connected else
                    "只读 RTDE · " + w.ip_edit.text().strip())
            if zero:
                text = ("采集前将执行控制器清零" if c.ur.connected else
                        "清零需在第一栏连接 UR5e RTDE，取消清零可只读采集")
            if c.ur.connected:
                text += "，停稳后查询补偿关节力矩"
            if w.locked:
                text = "离线 / 预览模式禁止采集"
            if self.refs.currentData() and not c.ur.connected and not w.locked:
                text = "采集前对照请在第一栏连接 RTDE 和夹爪。取消清零可仅在采集时读取 RTDE"
            self.hint.setText(text+"。请确认已静止、夹爪空载且无接触。")

    def begin(self):
        w, c = self.w, self.trial.c
        self.trial.refresh()
        if not self.start.isEnabled() or c.demo or w.closed:
            return
        root = Path(self.trial.directory.text().strip())
        try:
            check_name(self.name.text().strip())
            if not root.is_absolute():
                raise ValueError("请选择绝对保存路径。")
            config = dict(name=self.name.text().strip(), requested_s=self.duration.value(),
                          zero_ft=self.trial.zero_ft.isChecked(),
                          note=self.note.text().strip(), reference=self.refs.currentData(),
                          ip=c.ur.ip if c.ur.connected else w.ip_edit.text().strip(),
                          receiver="existing" if c.ur.connected else "receive_only")
            if not config["ip"]:
                raise ValueError("请在第一栏填写 UR5e IP。")
        except ValueError as exc:
            QMessageBox.warning(self, "静止空载采集", str(exc))
            return
        if config["zero_ft"]:
            if QMessageBox.question(self, "确认空载清零",
                    "即将改变 UR5e 控制器六维力零点。确认机械臂静止、夹爪空载且无外部接触？",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
            self.trial.refresh()
            if not self.start.isEnabled() or not self.trial.zero_ft.isChecked():
                return
        self.stop.clear()
        self.trial.folder = None
        self.trial.path.setText("本次记录目录：—")
        self.trial.count.setText("正在读取反馈…")
        self.hint.setText("采集期间请保持静止。停止采集仅结束记录。")
        self.clear_preview()
        self.live.setText("等待新的 RTDE 数据…")

        def work():
            try:
                ok = acquire(c, config, root, self.stop, self.message.emit)
                if not ok:
                    self.message.emit("error", "未开始采样，已取消或设备忙。")
                return ok
            except Exception as exc:
                self.message.emit("error", str(exc))
                raise

        w.run_async(self.job, work)

    def cancel(self):
        self.stop.set()
        self.finish.setEnabled(False)
        self.hint.setText("正在结束采集并保存已有帧…")

    def receive(self, kind, value):
        t = self.trial
        if kind == "zero":
            t.count.setText(value)
            self.w.append_log("[六维力] " + value)
        elif kind == "folder":
            t.receive(("folder", value))
        elif kind == "error":
            self.clear_preview()
            t.count.setText("采集中止 · " + value)
        elif kind == "live":
            elapsed, count, d = value
            move = np.max(np.abs(d["qd_rad_s"])) > QD_LIMIT
            t.count.setText(f"独立采集   {elapsed:.2f} s   ·   {count} 帧" +
                            ("   检测到关节运动" if move else ""))
            f = d["wrench"]
            self.preview(d["robot_s"], d["tcp"], d["qd_rad_s"], d["tcp_speed"], sample=d)
            self.live.setText(f"Fx / Fy / Fz (N)    {f[0]:.3f}   {f[1]:.3f}   {f[2]:.3f}\n"
                              f"Mx / My / Mz (N·m)    {f[3]:.4f}   {f[4]:.4f}   {f[5]:.4f}")
        elif kind == "done":
            pose = value.get("pose", {})
            msg = f'{value["result"]} · {value["samples"]} 帧 · {value.get("duration_s",0):.2f} s'
            if pose.get("motion_flag"):
                msg += "  检测到运动或开度变化，请复核"
            if "reference_error_deg" in pose:
                msg += f'  平均姿态差 {pose["reference_error_deg"]:.2f}°'
            t.count.setText(msg)
            self.w.append_log(f"[静止空载] {msg}  {t.folder}")
            from handle_multisource import receipt
            self.w.append_log(receipt(value))
            reason = value.get("torque_query", {}).get("unavailable")
            if reason:
                self.w.append_log("补偿关节力矩 · " + reason)
