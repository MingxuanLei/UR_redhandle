"""UR5e 统一工作站。python GUI_pv_integrated.py --demo 可离线测试电源流程。"""
import ipaddress
import sys
import threading
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QFileDialog, QGridLayout, QGroupBox, QLabel,
    QMainWindow, QMessageBox, QPushButton, QScrollArea, QSpinBox, QSplitter,
)
from GUI_pv import MainWindow
from system_coordinator import SystemCoordinator
from ur_dashboard import MODE_LABELS, SAFE_TO_START, parse_args


class Workstation(MainWindow):
    def __init__(self, args):
        # 直接构造集成协调器，原窗口的控件及槽函数继续绑定同一实例。
        QMainWindow.__init__(self)
        self.setWindowTitle("UR5e  |  电源管理 · 主从遥操作 · 示教回放与人工接管" +
                            ("   【离线演示】" if args.demo else ""))
        self.resize(1520, 980)
        self.setMinimumSize(1080, 710)
        self.coordinator = SystemCoordinator(args)
        self.db = self.coordinator.dashboard
        self.coordinator.log_signal.connect(self.append_log)
        self.coordinator.state_signal.connect(self.set_state)
        self.worker_done.connect(self.on_worker_done)
        self.worker_running = False
        self.job = ""
        self.pending_stop = False
        self.fault_stop = False
        self.exiting = False
        self.closed = False
        self.error = ""
        self._build_ui()
        self._add_dashboard(args)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh_status)
        self.timer.start(150)
        self.refresh_status()
        self.set_state("离线演示，仅模拟 Dashboard，硬件已禁用" if args.demo else "等待连接 Dashboard")

    def _add_dashboard(self, args):
        root = self.centralWidget().layout()
        splitter = self.centralWidget().findChild(QSplitter)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        controls = splitter.widget(0)
        controls.setParent(None)
        splitter.insertWidget(0, scroll)
        scroll.setWidget(controls)
        splitter.setSizes([445, 180, 125])
        self.log_box.document().setMaximumBlockCount(5000)
        self.connection_label.setWordWrap(True)
        self.state_label.setWordWrap(True)
        self.btn_safe_stop.setToolTip("停止全部控制并释放设备，保留 Dashboard 连接，不给 UR5e 下电。")
        self.btn_read_ur.setText("读取关节角（需重新准备）")
        self.ip_edit.setText(args.host)
        old = self.ip_edit.parentWidget().layout()
        old.itemAtPosition(0, 0).widget().hide()
        box = QGroupBox("Dashboard  ·  离线演示，真实设备已禁用" if args.demo else "UR5e  ·  Dashboard 电源管理")
        grid = QGridLayout(box)
        root.insertWidget(1, box)
        self.port = QSpinBox()
        self.port.setRange(1, 65535)
        self.port.setValue(args.port)
        self.ip_edit.setMaximumWidth(165)
        grid.addWidget(QLabel("UR5e IP"), 0, 0)
        grid.addWidget(self.ip_edit, 0, 1)
        grid.addWidget(QLabel("端口"), 0, 2)
        grid.addWidget(self.port, 0, 3)
        self.version = QLabel()
        grid.addWidget(self.version, 0, 7, 1, 3)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        grid.addWidget(self.summary, 1, 0, 1, 10)
        self.confirm = QCheckBox("已确认现场安全")
        self.confirm.toggled.connect(self.buttons)
        grid.addWidget(self.confirm, 2, 0, 1, 2)

        def button(name, slot, row, col, span=1):
            btn = QPushButton(name)
            btn.clicked.connect(slot)
            grid.addWidget(btn, row, col, 1, span)
            return btn

        self.connect_btn = button("连接 Dashboard", self.connect_dashboard, 0, 4)
        self.disconnect_btn = button("断开", lambda: self.dashboard_job("disconnect"), 0, 5)
        self.refresh_btn = button("刷新", lambda: self.dashboard_job("status"), 0, 6)
        self.on_btn = button("仅上电", lambda: self.power("power_on"), 2, 2, 2)
        self.start_btn = button("上电并松闸", lambda: self.power("startup"), 2, 4)
        self.off_btn = button("停止控制并下电", lambda: self.power("power_off"), 2, 5, 2)
        self.cancel_btn = button("取消电源操作", self.cancel, 2, 7)
        button("保存日志", self.save_log, 2, 8)
        button("清空日志", self.log_box.clear, 2, 9)
        self.details = QLabel()
        self.details.setAlignment(Qt.AlignCenter)
        self.status_tabs.addTab(self.details, "UR5e 详细状态")

    def save_log(self):
        path, _ = QFileDialog.getSaveFileName(self, "保存日志", "UR5e.log", "日志 (*.log *.txt)")
        if path:
            try:
                Path(path).write_text(self.log_box.toPlainText(), encoding="utf-8")
            except OSError as exc:
                QMessageBox.warning(self, "保存失败", str(exc))

    def append_log(self, text):
        if not text.startswith("[0") and not text.startswith("[1") and not text.startswith("[2"):
            text = datetime.now().strftime("[%H:%M:%S] ") + text
        super().append_log(text)

    def buttons(self):
        c, s = self.coordinator, self.db.fresh()
        idle = not (self.worker_running or self.exiting or c.halt.is_set())
        connected = self.db.controller is not None
        free = idle and not c.active
        edit = free and not connected and not c.devices
        self.ip_edit.setEnabled(edit)
        self.port.setEnabled(edit)
        self.connect_btn.setEnabled(edit)
        self.disconnect_btn.setEnabled(free and connected and not c.devices)
        self.refresh_btn.setEnabled(free and connected)
        power = bool(free and s and s.remote and not c.devices and not s.program_running
                     and s.safety in SAFE_TO_START)
        self.confirm.setEnabled(power)
        self.on_btn.setEnabled(power and self.confirm.isChecked() and s.mode == "POWER_OFF")
        self.start_btn.setEnabled(power and self.confirm.isChecked() and s.mode in ("POWER_OFF", "IDLE"))
        self.off_btn.setEnabled(self.can_power_off())
        self.cancel_btn.setEnabled(self.job in ("connect", "power_on", "startup", "下电", "下电退出")
                                   and not self.db.cancel.is_set())
        hardware = free and not c.demo
        ready = hardware and c.ready(s)
        self.btn_master_init.setEnabled(hardware and (ready or c.ready(s, connecting=True))
                                        and not c.master.initialized)
        self.btn_ur_connect.setEnabled(hardware and not c.ur.connected and c.ready(s, connecting=True))
        self.btn_gripper_connect.setEnabled(ready and not c.gripper.connected)
        self.btn_read_ur.setEnabled(ready)
        self.btn_prepare.setEnabled(ready and c.master.initialized)
        paired = ready and c.master.initialized and c.gripper.feedback_is_fresh()
        self.btn_start_teleop.setEnabled(paired and c.preparation_done)
        self.btn_stop_teleop.setEnabled(idle and c.teleop_running)
        self.btn_start_record.setEnabled(idle and c.teleop_running and not c.recording and c.ready(s))
        self.btn_stop_record.setEnabled(idle and c.recording)
        self.btn_load_replay.setEnabled(free)
        self.btn_start_replay.setEnabled(paired and c.loaded_trajectory is not None)
        self.btn_stop_replay.setEnabled(idle and c.replay_running)
        self.takeover_check.setEnabled(free)
        self.btn_safe_stop.setEnabled(not self.closed and not self.pending_stop and
                                      self.job not in ("释放设备", "退出", "下电", "下电退出", "关闭通信"))

    def can_power_off(self):
        c, s = self.coordinator, self.db.fresh()
        return bool(not self.worker_running and not self.exiting and not c.halt.is_set()
                    and s and s.remote and s.mode in ("IDLE", "RUNNING")
                    and (not s.program_running or c.session_ok))

    def refresh_status(self):
        c, s = self.coordinator, self.db.fresh()
        if self.job not in ("释放设备", "下电", "退出", "下电退出", "关闭通信"):
            super().refresh_status()
        self.version.setText(self.db.version)
        if s:
            parts = [f"Dashboard 已连接", f"{s.mode}  {MODE_LABELS.get(s.mode, '')}",
                     f"安全状态 {s.safety}", "远程控制" if s.remote else "本地控制",
                     "程序运行中" if s.program_running else "无程序运行"]
            self.summary.setText("     |     ".join(parts))
            self.summary.setStyleSheet("color:#19704c" if s.remote and s.safety == "NORMAL"
                                       else "color:#b65018;font-weight:bold")
            self.details.setText("\n".join(parts + [self.db.version, c.takeover_last_reason]))
        else:
            self.summary.setText("Dashboard 未连接或状态已过期，电源状态未知")
            self.summary.setStyleSheet("")
            self.details.setText("无有效状态")
        if not s or not s.remote or s.safety not in SAFE_TO_START or s.program_running:
            self.confirm.setChecked(False)
        if (c.ur.connected and not c.halt.is_set() and not self.pending_stop
                and self.job not in ("连接UR5e", "释放设备", "下电", "退出", "下电退出")
                and (not c.ready(s) or not c.receive_ok())):
            self.append_log("[WARN] 运行条件失效，停止控制，请检查示教器和通信。")
            c.request_stop()
            c.session_ok = False
            self.set_state("通信或运行条件异常，已请求停止。请检查现场、支撑主端后释放设备。")
            if not self.worker_running:
                self.run_async("异常停止", c.stop_motion)
            else:
                self.fault_stop = True
                self.pending_stop = True
        self.buttons()


    def run_async(self, label, func):
        if self.worker_running or self.closed:
            return
        c = self.coordinator
        if c.demo and label in ("主端初始化", "连接UR5e", "连接夹爪", "准备模式", "启动遥操作", "启动示教回放"):
            return
        self.job = label
        self.worker_running = True
        self.error = ""
        self.db.cancel.clear()
        self.buttons()
        self.set_state(self.title(label) + "…")

        def work():
            ok = False
            try:
                if label in ("准备模式", "启动遥操作", "启动示教回放", "连接夹爪"):
                    c.check_motion()
                if not self.pending_stop:
                    ok = bool(func())
            except Exception as exc:
                self.error = str(exc)
                c.log(f"[错误] {label}：{exc}")
            finally:
                self.worker_done.emit(label, ok)

        threading.Thread(target=work, daemon=True, name=label).start()

    @staticmethod
    def title(label):
        return {"connect": "连接 Dashboard", "disconnect": "断开 Dashboard",
                "power_on": "仅上电", "startup": "上电并松闸", "status": "读取机器人状态"}.get(label, label)

    def on_worker_done(self, label, ok):
        self.worker_running = False
        self.job = ""
        self.db.cancel.clear()
        result = self.title(label) + ("成功" if ok else "未完成，请查看日志")
        self.append_log(result)
        if self.pending_stop:
            self.pending_stop = False
            if self.fault_stop:
                self.fault_stop = False
                self.run_async("异常停止", self.coordinator.stop_motion)
            else:
                self.safe_stop_async()
            return
        if label == "关闭通信" and ok:
            self.closed = True
            self.close()
            return
        if self.exiting and ok:
            self.run_async("关闭通信", self.quit_dashboard)
            return
        self.exiting = False
        if label == "异常停止":
            result = "已请求停止，请检查现场、支撑主端后释放设备"
        self.set_state(self.error or result)
        self.refresh_status()

    def connect_dashboard(self):
        host = self.ip_edit.text().strip()
        if not self.coordinator.demo:
            try:
                ipaddress.ip_address(host)
            except ValueError:
                QMessageBox.warning(self, "连接设置", "请输入有效的机器人 IP")
                return
        self.dashboard_job("connect", host=host, port=self.port.value())

    def dashboard_job(self, action, **options):
        self.confirm.setChecked(False)
        self.run_async(action, lambda: self.db.submit(action, **options).result())

    def connect_ur_async(self):
        host = self.ip_edit.text().strip()
        self.run_async("连接UR5e", lambda: self.coordinator.connect_arm(host))

    def cancel(self):
        self.db.cancel.set()
        self.set_state("已请求取消后续电源指令，已发送的指令不能撤回，设备停止将继续")
        self.buttons()

    def power(self, action):
        target = "离线模拟器" if self.coordinator.demo else self.ip_edit.text().strip()
        prompt = {"power_on": "仅上电，不发送松闸指令。",
                  "startup": "上电并释放制动器，机械臂可能轻微移动。",
                  "power_off": "停止控制，关闭夹爪通信，失能主端并给 UR5e 下电。控制柜保持运行。"}[action]
        if QMessageBox.question(self, "确认操作", f"{target}\n{prompt}\n请确认人员、工件、负载及外围设备允许该操作。",
                                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        if action == "power_off":
            if self.can_power_off():
                self.release("下电", True)
        elif self.confirm.isChecked() and not self.coordinator.devices:
            self.dashboard_job(action)

    def safe_stop_async(self):
        self.coordinator.request_stop()
        if self.worker_running:
            self.pending_stop = True
            self.db.cancel.set()
            self.set_state("已发出停止请求，等待当前任务退出后释放设备")
            self.buttons()
            return
        self.release("释放设备", False)

    def release(self, label, power_off):
        self.coordinator.request_stop()
        self.confirm.setChecked(False)
        self.run_async(label, lambda: self.coordinator.release(power_off))

    def quit_dashboard(self):
        self.db.submit("quit").result()
        self.db.join()
        return True

    def closeEvent(self, event):
        if self.closed:
            self.timer.stop()
            event.accept()
            return
        event.ignore()
        if self.worker_running or self.exiting:
            self.append_log("请等待当前任务完成，也可先停止全部控制或取消电源操作。")
            return
        box = QMessageBox(self)
        box.setWindowTitle("退出工作站")
        box.setText("将停止控制，保存进行中的记录，关闭夹爪通信并失能主端。请确认负载及现场条件。")
        keep = box.addButton("退出，保持当前电源状态", QMessageBox.AcceptRole)
        off = box.addButton("下电并退出", QMessageBox.DestructiveRole)
        off.setEnabled(self.can_power_off())
        cancel = box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(cancel)
        box.exec()
        chosen = box.clickedButton()
        if chosen not in (keep, off) or self.worker_running or (chosen == off and not self.can_power_off()):
            return
        self.exiting = True
        self.release("下电退出" if chosen == off else "退出", chosen == off)


def main():
    args = parse_args()
    if not 1 <= args.port <= 65535:
        raise SystemExit("端口范围为 1～65535")
    app = QApplication(sys.argv[:1])
    window = Workstation(args)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
