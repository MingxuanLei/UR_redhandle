"""Static sampling controls for the fifth tab. No motion calls."""
import threading
from pathlib import Path

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QComboBox, QFileDialog, QGroupBox, QHBoxLayout, QLabel,
                               QLineEdit, QMessageBox, QPushButton, QSpinBox, QVBoxLayout)

from handle_static import references, angle_difference, collect, check_name, QD_LIMIT
from handle_trial import save
from redhandle_coordinator import feedback
import ur_pv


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
        self.pick.setToolTip("可选。读取历史 trial.npz 中的五个实际姿态，仅供比较，不移动设备。")
        self.pick.clicked.connect(self.choose)
        self.refs.currentIndexChanged.connect(self.update_reference)
        row(self.pick, self.refs)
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
        file, _ = QFileDialog.getOpenFileName(self, "选原任务实验的 trial.npz",
                                               self.trial.directory.text(), "回放记录 (trial.npz)")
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
            self.live.setText("参考 TCP 旋转向量 (rad)   " +
                              "   ".join(f"{x:.4f}" for x in ref["rotvec_rad"]) +
                              "\n仅比较姿态，不发送动作。")
        else:
            self.live.setText("未选参考，按实际 TCP 统计。")

    def refresh(self, free):
        w = self.w
        busy = w.worker_running and w.job == self.job
        available = free and not w.locked and not getattr(getattr(w, "force", None), "job", None)
        for widget in (self.name, self.duration, self.note, self.pick, self.refs):
            widget.setEnabled(free)
        zero = self.trial.zero_ft.isChecked()
        self.start.setEnabled(available and (not zero or self.trial.c.ur.connected))
        self.finish.setEnabled(busy and not self.stop.is_set())
        if not busy:
            c = self.trial.c
            text = ("复用已连接 RTDE 接收端" if c.ur.connected else
                    "只读 RTDE · " + w.ip_edit.text().strip())
            if zero:
                text = ("采集前将执行控制器清零" if c.ur.connected else
                        "清零需在第一栏连接 UR5e RTDE，取消清零可只读采集")
            if c.ur.connected:
                text += "，停稳后查询补偿关节力矩"
            if w.locked:
                text = "离线 / 预览模式禁止采集"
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
            t.count.setText("采集中止 · " + value)
        elif kind == "live":
            elapsed, count, d = value
            move = np.max(np.abs(d["qd_rad_s"])) > QD_LIMIT
            t.count.setText(f"独立采集   {elapsed:.2f} s   ·   {count} 帧" +
                            ("   检测到关节运动" if move else ""))
            f = d["wrench"]
            opening = f'{d["opening"]:.3f}' if np.isfinite(d["opening"]) else "未知"
            text = (f"Fx / Fy / Fz (N)    {f[0]:.3f}   {f[1]:.3f}   {f[2]:.3f}    开度 {opening}\n"
                    f"Mx / My / Mz (N·m)    {f[3]:.4f}   {f[4]:.4f}   {f[5]:.4f}")
            ref = self.refs.currentData()
            if ref:
                text += f'    姿态差 {angle_difference(ref["rotvec_rad"], d["tcp"][3:]):.2f}°'
            self.live.setText(text)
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
