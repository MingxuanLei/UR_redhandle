"""普通 PV 示教及固定支架双向 规划回放。"""
import threading
import json
from handle_multisource import receipt
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, Signal, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QCheckBox, QMessageBox, QFileDialog, QLineEdit, QGroupBox, QSpinBox, QDoubleSpinBox)
from ur_pv import REPLAY_MASTER_PV_VEL_MAX
from handle_trial import (ROOT, digest, load_candidate, replay_teach, run_trial,
                          MIN_PERCENT, MAX_PERCENT, rotation_steps)
from handle_plan import display_warnings
from handle_fusion import KIND, Task, load_task, generate, timing, DT
from handle_fused_replay import run_fused, START_TOL, valid_opening
from handle_retreat import FollowSession
from handle_static_panel import StaticPanel
from handle_zero_guide import ZeroGuide
from handle_autonomous import (AUTO_KIND, RETREATS, OUTPUT, AutonomousTask, generate_auto,
                               load_auto, auto_duration)

GUI_DEFAULT_SPEED_PERCENT = 100


class TrialPanel(QWidget):
    message = Signal(object)
    job = "轨迹回放"

    def __init__(self, window):
        super().__init__()
        self.w = window
        self.c = window.coordinator
        self.plan = self.source = self.fingerprint = None
        self.loading = False
        self.stop = threading.Event()
        self.session = None
        self.message.connect(self.receive)
        root = QVBoxLayout(self)
        cols = QHBoxLayout()
        root.addLayout(cols)
        playback = QGroupBox("1. 示教回放")
        log = QGroupBox("2. 六维力记录")
        cols.addWidget(playback,1)
        cols.addWidget(log,1)
        left, right = QVBoxLayout(playback), QVBoxLayout(log)
        self.load = QPushButton("加载轨迹或任务 .npz")
        self.merge = QPushButton("从离线规划生成完整任务…")
        self.start = QPushButton("开始示教回放")
        self.cancel = QPushButton("停止示教回放")
        self.cancel.setStyleSheet("QPushButton:enabled {font-weight:bold;}")
        self.desc = QLabel("未加载轨迹")
        self.state = QLabel("自主松爪撤离选 autonomous_task.npz。需要保持夹持或人工接管选 full_task.npz。")
        self.reason = QLabel()
        self.reason.setWordWrap(True)
        left.addWidget(self.load)
        self.auto_merge = QPushButton("融合撤离示教，生成自主任务…")
        self.auto_merge.setToolTip("选择 retreat_*.npz，按文件摘要自动匹配 full_task.npz，另存到 autonomous_tasks。")
        self.auto_merge.clicked.connect(self.generate_autonomous)
        build_row = QHBoxLayout()
        build_row.addWidget(self.merge)
        build_row.addWidget(self.auto_merge)
        left.addLayout(build_row)
        speed_row = QHBoxLayout()
        self.speed = QSpinBox()
        self.speed.setRange(MIN_PERCENT,MAX_PERCENT)
        self.speed.setSingleStep(5)
        self.speed.setSuffix(" %")
        self.speed.setValue(GUI_DEFAULT_SPEED_PERCENT)
        self.speed.setToolTip("相对原始旋转规划速度，100% 对应原规划时长。仅在启动前设置。")
        speed_row.addWidget(QLabel("旋转速度"))
        speed_row.addWidget(self.speed,1)
        self.retreat_speed = QSpinBox()
        self.retreat_speed.setRange(10,100)
        self.retreat_speed.setSingleStep(5)
        self.retreat_speed.setSuffix(" %")
        self.retreat_speed.setValue(GUI_DEFAULT_SPEED_PERCENT)
        self.retreat_speed.setToolTip("仅调节松爪确认后的撤离速度。100% 为处理后的原示教时间。")
        speed_row.addWidget(QLabel("撤离速度"))
        speed_row.addWidget(self.retreat_speed,1)
        left.addLayout(speed_row)
        self.follow = QCheckBox("主端 PV 跟随，完成后等待接管")
        self.follow.setToolTip("仅完整任务。M7 增益沿用首页。跟随中不按主端位置差停机，不启用力矩接管。")
        self.follow_speed = QDoubleSpinBox()
        self.follow_speed.setRange(.05, REPLAY_MASTER_PV_VEL_MAX)
        self.follow_speed.setSingleStep(.05)
        self.follow_speed.setSuffix(" rad/s")
        self.follow_speed.setValue(REPLAY_MASTER_PV_VEL_MAX)
        self.follow_speed.setToolTip("仅限完整任务的主端 J1～J6 动态跟随，起点对齐和从端速度保持不变。")
        follow_row = QHBoxLayout()
        follow_row.addWidget(self.follow)
        follow_row.addStretch()
        follow_row.addWidget(QLabel("跟随上限"))
        follow_row.addWidget(self.follow_speed)
        left.addLayout(follow_row)
        self.estimate = QLabel()
        self.estimate.setWordWrap(True)
        self.speed.valueChanged.connect(self.update_duration)
        self.retreat_speed.valueChanged.connect(self.update_duration)
        self.update_duration()
        for widget in (self.estimate,self.start,self.cancel,self.desc,self.state,self.reason):
            left.addWidget(widget)
        self.take = QPushButton("接管并开始撤离示教")
        self.finish = QPushButton("停止遥操作并保存")
        self.take.clicked.connect(self.take_retreat)
        self.finish.clicked.connect(self.finish_retreat)
        self.take.setAutoDefault(False)
        self.finish.setAutoDefault(False)
        self.record_retreat = QCheckBox("记录撤离轨迹")
        self.record_retreat.setChecked(True)
        self.record_retreat.setToolTip("可在回放前或等待接管时选择。关闭后仍可遥操作，六维力由右侧独立设置。")
        self.record_retreat.toggled.connect(self.refresh)
        takeover_row = QHBoxLayout()
        takeover_row.addWidget(self.record_retreat)
        takeover_row.addWidget(self.take, 1)
        left.addLayout(takeover_row)
        left.addWidget(self.finish)
        self.retreat_info = QLabel()
        self.retreat_info.setWordWrap(True)
        self.retreat_info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        right.addWidget(self.retreat_info)
        self.zero_guide = ZeroGuide(self)
        left.addWidget(self.zero_guide)
        left.addStretch()
        self.record = QCheckBox("回放时记录六维力、电流和目标力矩（含撤离）")
        self.record.setToolTip("同步读取 TCP 与法兰六维力、J1～J6 电流和目标力矩。仅独立静止采集查询补偿关节力矩。")
        self.record.setChecked(True)
        self.directory = QLineEdit(str(ROOT))
        self.choose_dir = QPushButton("选择保存目录")
        self.open_dir = QPushButton("打开记录目录")
        self.zero_ft = QCheckBox("采集前控制器清零（回放记录及独立采集）")
        self.zero_ft.setChecked(True)
        self.zero_ft.setToolTip("仅限静止空载、无接触。沿用同一零点或已夹持时请取消勾选。")
        self.zero_ft.toggled.connect(self.refresh)
        self.experiment = QComboBox()
        self.experiment.addItems(["真实手柄操作", "动态空载对照"])
        self.experiment.setToolTip("仅自主任务可选动态空载。实机仍按原轨迹运动和开合夹爪，全程需无接触。")
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("自主任务类型"))
        mode_row.addWidget(self.experiment, 1)
        right.addLayout(mode_row)
        right.addWidget(self.record)
        right.addWidget(self.zero_ft)
        right.addWidget(self.directory)
        buttons = QHBoxLayout()
        buttons.addWidget(self.choose_dir)
        buttons.addWidget(self.open_dir)
        right.addLayout(buttons)
        self.count = QLabel("运行记录：待机")
        self.path = QLabel("本次记录目录：—")
        for widget in (self.desc,self.state,self.count,self.path):
            widget.setWordWrap(True)
            widget.setTextFormat(Qt.PlainText)
            widget.setTextInteractionFlags(Qt.TextSelectableByMouse)
        right.addWidget(self.count)
        right.addWidget(self.path)
        self.static = StaticPanel(self)
        right.addWidget(self.static)
        right.addStretch()
        warning = QLabel("六维力仅作记录，不按力或力矩自动停机。回放前请确认路径、负载及现场防护。")
        warning.setWordWrap(True)
        warning.setStyleSheet("font-weight:bold; padding:4px")
        root.addWidget(warning)
        root.addStretch()
        self.folder = None
        self.samples = 0
        self.load.clicked.connect(self.choose)
        self.merge.clicked.connect(self.generate_task)
        self.start.clicked.connect(self.execute)
        self.cancel.clicked.connect(self.cancel_job)
        self.experiment.currentIndexChanged.connect(self._experiment_changed)
        self.record.toggled.connect(self.refresh)
        self.follow.toggled.connect(self.refresh)
        self.choose_dir.clicked.connect(self.select_directory)
        self.open_dir.clicked.connect(self.open_directory)
        self.refresh()

    def _experiment_changed(self, index):
        if index:
            self.record.setChecked(True)
        self.refresh()
        if isinstance(self.plan, AutonomousTask):
            self.state.setText("动态空载：原轨迹和夹爪动作不变，请确认整条路径无接触。" if index
                               else "真实手柄操作：请复核工件初态、松爪条件及撤离间隙。")

    def select_directory(self):
        path = QFileDialog.getExistingDirectory(self,"选择保存目录",self.directory.text())
        if path:
            self.directory.setText(path)
            self.folder = None

    def open_directory(self):
        path = self.folder or Path(self.directory.text().strip())
        if not path.is_dir() or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.resolve()))):
            QMessageBox.information(self,"记录目录","尚未生成记录目录或无法打开。")

    def update_duration(self):
        percent = self.speed.value()
        if isinstance(self.plan,AutonomousTask):
            speed = self.retreat_speed.value()
            duration = auto_duration(self.plan,percent,speed)
            text = f"抓取、松爪按示教节奏 · 参考时长 {duration:.1f} s（另计移入、对齐和反馈等待）"
        elif isinstance(self.plan,Task):
            d = timing(self.plan,percent)
            text = (f"抓取 1×  {d['grasp_s']:.2f} s  +  复核 {d['hold_s']:.1f} s  +  "
                    f"旋转 {d['rotation_s']:.2f} s  ≈  {d['duration_s']:.2f} s")
        elif self.plan:
            text = f"旋转预计 {rotation_steps(self.plan,percent)*DT:.2f} s"
        else:
            text = "仅调节旋转段，普通示教按原速回放。"
        self.estimate.setText(text)

    def clear(self):
        self.zero_guide.ref = None
        self.experiment.setCurrentIndex(0)
        self.plan = self.source = self.fingerprint = None
        self.follow.setChecked(False)
        self.session = None
        self.retreat_info.clear()
        self.speed.setValue(GUI_DEFAULT_SPEED_PERCENT)
        self.retreat_speed.setValue(GUI_DEFAULT_SPEED_PERCENT)
        self.update_duration()
        self.desc.setText("未加载轨迹")
        self.desc.setToolTip("")
        self.state.setText("请加载轨迹。")

    def refresh(self):
        w,c = self.w,self.c
        active = w.job == self.job and w.worker_running
        free = not (self.loading or w.worker_running or w.exiting or c.active or c.saving
                    or w.camera_busy() or w.plan.job or c.halt.is_set())
        auto = isinstance(self.plan, AutonomousTask)
        self.follow.setText("主端 PV 跟随，撤离后停稳" if auto else "主端 PV 跟随，完成后等待接管")
        self.start.setText("开始自主回放（含松爪撤离）" if auto else "开始示教回放")
        self.retreat_speed.setEnabled(free and auto)
        self.auto_merge.setEnabled(free and (not w.locked or getattr(w,"offline",False)) and not c.devices)
        for widget in (self.record_retreat,self.take,self.finish):
            widget.setVisible(not auto)
        self.follow.setEnabled(free and isinstance(self.plan,Task) and not w.locked)
        self.follow_speed.setEnabled(self.follow.isEnabled() and self.follow.isChecked())
        session = self.session if active else None
        stage = session.stage if session else ""
        usable = bool(session and not self.stop.is_set() and not c.halt.is_set()
                      and not session.finish.is_set() and c.ready(w.db.fresh()))
        waiting = usable and stage=="waiting" and not session.take.is_set()
        self.record_retreat.setEnabled(not auto and (waiting or (self.follow.isEnabled() and self.follow.isChecked())))
        record = self.record_retreat.isChecked()
        self.take.setEnabled(waiting)
        self.take.setText("接管并开始撤离示教" if record else "接管并开始遥操作")
        self.finish.setEnabled(usable and stage=="manual")
        self.finish.setText("停止遥操作并保存" if record else "停止遥操作")
        self.cancel.setText({"waiting":"结束跟随，保持夹持",
                             "manual":"中止撤离示教" if record else "中止遥操作",
                             "handover":"取消接管"}.get(stage, "停止示教回放"))
        self.load.setEnabled(free)
        self.speed.setEnabled(free and self.plan is not None)
        self.merge.setEnabled(free and not self.w.locked and not c.devices)
        self.merge.setToolTip("离线合并规划关联的普通示教。生成前请释放设备，已有任务可直接加载。")
        self.cancel.setEnabled(active and not self.stop.is_set())
        self.experiment.setEnabled(auto and free and (not w.locked or getattr(w,'offline',False)))
        self.zero_guide.setVisible(bool(auto and self.experiment.currentIndex()))
        if auto and self.experiment.currentIndex():
            self.zero_guide.update_live(free)
        if auto and self.experiment.currentIndex():
            self.start.setText("开始动态空载回放（实机）")
        self.record.setEnabled(free and not w.locked and not self.experiment.currentIndex())
        self.zero_ft.setEnabled(free and not w.locked)
        self.static.refresh(free)
        self.directory.setEnabled(free and not w.locked)
        self.choose_dir.setEnabled(self.directory.isEnabled())
        reason = self._playback_block_reason() if self.source and free else ""
        self.start.setEnabled(bool(free and self.source and not reason))
        self.reason.setText(reason)
        self.reason.setVisible(bool(reason))
        self.start.setToolTip(reason)
        self.cancel.setToolTip("中断只保留已有记录，文件将标为 interrupted。" if stage=="manual" and (record or self.record.isChecked())
                               else "请求停止任务。已发出的夹爪指令可能继续执行，请核实夹爪状态。")

    def _playback_block_reason(self):
        w, c = self.w, self.c
        if w.locked:
            return "离线模式已禁用实机回放。请不带 --offline 参数启动工作站。"
        status = w.db.fresh()
        if not c.ready(status):
            reason = w._connection_block_reason(status)
            if reason:
                return "回放未就绪，请检查第一栏。" + reason
            return "请在第一栏连接 UR5e RTDE 和末端夹爪。停止遥操作后保留设备连接。"
        if (self.record.isChecked() and self.zero_ft.isChecked()
                and self.plan is not None and not isinstance(self.plan, Task)):
            return "单独旋转从夹持状态开始，请取消“采集前控制器清零”，保留夹持预载。"
        if self.follow.isChecked() and not c.master.initialized:
            return "主端跟随需要先在第一栏初始化主端。"
        if self.plan is None and not c.master.initialized:
            return "普通 PV 回放需要在第一栏初始化主端。"
        if not c.gripper.feedback_is_fresh():
            return "请在第一栏连接末端夹爪并确认反馈正常。"
        return ""

    def take_retreat(self):
        s = self.session
        if s and s.stage=="waiting" and self.take.isEnabled() and not self.stop.is_set():
            self.take.setEnabled(False)
            self.record_retreat.setEnabled(False)
            s.record_trajectory = self.record_retreat.isChecked()
            s.take.set()

    def finish_retreat(self):
        if self.session and self.session.stage=="manual" and self.finish.isEnabled():
            self.finish.setEnabled(False)
            self.session.finish.set()

    def choose(self):
        file,_ = QFileDialog.getOpenFileName(self,"加载示教、完整任务或自主任务",str(OUTPUT if OUTPUT.exists() else ROOT.parent/"handle_tasks"),
                                              "轨迹文件 (*.npz)")
        if file:
            self.load_path(file)

    def generate_task(self):
        file,_ = QFileDialog.getOpenFileName(self,"选择关联普通示教的双向规划",
                                              str(ROOT.parent/"handle_plans"),"规划 (offline_plan.npz)")
        if file and self.merge.isEnabled():
            self.load_path(file,merge=True)

    def generate_autonomous(self):
        file,_ = QFileDialog.getOpenFileName(self,"选择撤离示教，自动匹配原始完整任务",
                                             str(RETREATS),"撤离示教 (retreat_*.npz)")
        if file and self.auto_merge.isEnabled():
            self.load_path(file,autonomous=True)

    def load_path(self,file,merge=False,autonomous=False):
        self.clear()
        self.loading = True
        self.state.setText("正在读取并核对轨迹…")
        self.w.buttons()
        path = Path(file).resolve()
        def work():
            try:
                if merge or autonomous:
                    task = generate_auto(path) if autonomous else generate(path)
                    self.message.emit(("loaded",(task.path,task.sha,task)))
                    return
                fingerprint = digest(path)
                with np.load(path,allow_pickle=False) as data:
                    kind = str(data.get("record_type","ordinary"))
                if kind == AUTO_KIND:
                    plan = load_auto(path)
                elif kind == KIND:
                    plan = load_task(path)
                elif kind == "offline_plan":
                    plan = load_candidate(path)
                elif kind == "ordinary" and self.c.load_trajectory(str(path)):
                    plan = None
                else:
                    raise ValueError("无法加载，请检查文件类型和配套来源，详情见日志。")
                if fingerprint != digest(path):
                    raise ValueError("读取期间文件发生变化，请重新加载。")
                self.message.emit(("loaded",(path,fingerprint,plan)))
            except Exception as exc:
                self.message.emit(("error",str(exc)))
        threading.Thread(target=work,daemon=True).start()

    def receive(self, msg):
        kind,value = msg
        if kind=="retreat_count":
            label = "撤离轨迹" if self.record_retreat.isChecked() else "撤离六维力"
            self.retreat_info.setText(f"{label}记录中 · {value} 帧")
            return
        if kind in ("retreat_saved","wrench_saved"):
            label = "撤离轨迹：" if kind=="retreat_saved" else "撤离六维力："
            self.retreat_info.setText(label + value)
            self.w.append_log("[撤离] " + value)
            return
        if kind=="status":
            self.refresh()
        if kind == "sample":
            self.samples += 1
            if self.samples % 5 == 1:
                self.count.setText(f"记录中    {self.samples} 帧")
            return
        if kind == "folder":
            self.folder = Path(value)
            self.path.setText("本次记录目录："+value)
            return
        if kind in ("loaded","error"):
            self.loading = False
            if kind == "loaded":
                self.source,self.fingerprint,self.plan = value
                self.zero_guide.ref = None
                self.experiment.setCurrentIndex(0)
                if self.plan:
                    record = self.plan.info if isinstance(self.plan,Task) else self.plan.report
                    direction = record["direction"].replace("_to_", " → ")
                if isinstance(self.plan,AutonomousTask):
                    peak = record["validation"]["pre_open_peak_mm"]
                    self.desc.setText(f"自主任务 · {direction} · 抓取、旋转、原位松爪、撤离\n{self.source.parent.name}")
                    self.desc.setToolTip(str(self.source))
                    self.w.append_log(f"[自主任务] {self.source}")
                    value = (f"已排除松爪前最大 {peak:.2f} mm 位移。请核实无需卸载、原位松爪及修正路径的间隙。"
                             "本任务不等待人工接管。")
                elif isinstance(self.plan,Task):
                    self.desc.setText(f"完整任务 · 原速示教夹持 + {direction}"
                                      f"\n{self.source.parent.name} / {self.source.name}")
                    self.desc.setToolTip(str(self.source))
                    self.w.append_log(f"[完整任务] {self.source}")
                    value = "请先确认夹爪空载且已脱离手柄。开度不足时可在回放确认框选择原地张开。"
                elif self.plan:
                    self.desc.setText(f"{direction} 夹持后全程   ·   {self.source.parent.name}")
                    value = f"请先在 {direction[0]} 位夹稳并停止遥操作。回放时自动检查起点。"
                else:
                    self.desc.setText("普通 PV 示教   ·   "+self.source.name)
                    value = "沿用第一栏 PV 参数，回放会先移动到示教起点。"
            self.update_duration()
            self.w.buttons()
        if kind in ("result","error_run") and self.record.isChecked():
            self.count.setText(f"回放记录    {self.samples} 帧" if self.samples else "无有效回放记录")
            if kind == "result" and self.folder and self.samples:
                try:
                    info = json.loads((self.folder / "trial.json").read_text(encoding="utf8"))
                    if info.get("valid_frames"):
                        self.w.append_log(receipt(info))
                except (OSError, ValueError):
                    self.w.append_log("未能读取记录摘要，请检查 trial.json。")
        self.state.setText(value)
        self.w.append_log("[回放] "+value)

    def confirm_open_and_replay(self, text, actual, target):
        box = QMessageBox(self)
        box.setWindowTitle("确认空载夹爪张开并回放")
        box.setIcon(QMessageBox.Warning)
        box.setTextFormat(Qt.PlainText)
        box.setText(f"当前开度 {actual:.4f}，示教起始开度 {target:.4f}。\n"
                    "确认夹爪空载、已脱离手柄，夹指张开范围内无人或障碍物。\n"
                    "确认后夹爪会先原地张开，到位后机械臂自动移至起点并回放。\n"
                    "若仍夹持物体或无法确认，请取消。")
        box.setInformativeText(text)
        accept = box.addButton("确认空载，张开并回放", QMessageBox.AcceptRole)
        cancel = box.addButton(QMessageBox.Cancel)
        cancel.setText("取消")
        box.setDefaultButton(cancel)
        box.setEscapeButton(cancel)
        box.exec()
        return box.clickedButton() is accept

    def execute(self):
        self.refresh()
        if not self.start.isEnabled():
            return
        w = self.w
        dynamic_free = self.experiment.currentIndex() == 1
        logging = self.record.isChecked()
        reference = self.zero_guide.ref if dynamic_free else None
        if dynamic_free and not (logging and isinstance(self.plan, AutonomousTask)):
            return
        zero_ft = logging and self.zero_ft.isChecked()
        root = Path(self.directory.text().strip()).expanduser()
        if logging and not root.is_absolute():
            QMessageBox.warning(self,"记录目录","请选择绝对路径。")
            return
        source, fingerprint, plan = self.source,self.fingerprint,self.plan
        percent = self.speed.value()
        retreat_percent = self.retreat_speed.value()
        auto = isinstance(plan,AutonomousTask)
        follow = isinstance(plan,Task) and self.follow.isChecked()
        follow_speed = self.follow_speed.value()
        confirmed_opening = None
        if plan:
            record = plan.info if isinstance(plan,Task) else plan.report
            start, goal = record["direction"].split("_to_")
        if isinstance(plan,Task):
            gripper = self.c.gripper
            actual = gripper.get_actual_opening() if gripper.feedback_is_fresh() else None
            if not valid_opening(actual):
                self.receive(("error_run", "夹爪反馈无效或已过期，请检查夹爪连接。"))
                return
            target = float(plan.data["opening_reference"][0])
            if actual < target - START_TOL:
                confirmed_opening = float(actual)
            finish_text = ("终点等待人工接管，不自动松爪。" if follow else "终点不自动松爪或返回。")
            if auto:
                finish_text = (f"自动原位松爪并撤离（{retreat_percent}%），不等待接管。\n"
                               "本次确认表示已核实支架和工具一致、手柄初态正确、无需先卸载，"
                               "并已核查夹指张开和撤离间隙。开度反馈不能证明已脱离。")
            if dynamic_free:
                finish_text = (f"夹爪将实际闭合、张开并撤离（{retreat_percent}%）。\n"
                               "动态空载必须全程无接触。确认工件和障碍物已移出整条路径，人员远离运动范围。\n")
            text = (f"完整任务 · UR {plan.rotation.report['grasp']['robot_ip']}\n"
                    f"示教 {plan.info['teach']}\n"
                    f"将从当前位置 moveJ 到示教第一帧，再接近、闭合夹爪并旋转至预测 {goal} 位。"
                    + (f"主端六轴跟随上限 {follow_speed:.2f} rad/s，M7 自动跟随。请清空两端工作区。\n"
                       "跟随途中不按主端位置偏差停机。"
                       if follow else "主端不跟随。")
                    + finish_text + "\n"
                    + "请核对起点路径、支架摆放、TCP、行程、夹爪空载及防护。开度无法证明抓稳。\n"
                    +"\n".join(display_warnings(plan.info["warnings"])))
        elif plan:
            text = (f"将从当前夹持 {start} 位运动到 {goal} 位，不自动返回或松爪。\n"
                    "请确认支架、TCP、机构行程及防护已核实。\n"
                    +"\n".join(display_warnings(plan.report["warnings"])))
        else:
            text = "普通示教将移动 UR5e 到起点，并驱动主端和夹爪。请确认起点及路径。"
        if plan:
            text = f"{start} → {goal}   旋转速度 {percent}%   {self.estimate.text()}\n"+text
        prompt = f"{source.name}\n{text}\n本次不按力或力矩自动停止。"
        if dynamic_free:
            prompt = "动态空载对照 · 实机运动，非仿真，强制记录。\n" + self.zero_guide.summary.text() + "\n" + prompt
        if zero_ft:
            prompt += "\n将先执行 UR5e 控制器清零。请确认当前静止、夹爪空载且无外部接触。\n"
        if confirmed_opening is not None:
            if not self.confirm_open_and_replay(prompt, confirmed_opening, target):
                return
        elif QMessageBox.question(self, "确认实机回放", prompt+"确认回放？",
                                  QMessageBox.Yes|QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        self.refresh()
        if not self.start.isEnabled() or self.source != source or percent != self.speed.value():
            return
        if dynamic_free and reference is not self.zero_guide.ref:
            return
        if dynamic_free != (self.experiment.currentIndex() == 1):
            return
        if logging != self.record.isChecked() or zero_ft != (logging and self.zero_ft.isChecked()):
            return
        if self.plan is not plan or (auto and retreat_percent != self.retreat_speed.value()):
            return
        if follow != (isinstance(plan,Task) and self.follow.isChecked()) or (
                follow and follow_speed != self.follow_speed.value()):
            return
        self.session = None
        if follow:
            gains = (follow_speed, w.replay_tool_kp.value(), w.replay_tool_kd.value())
            self.session = FollowSession(self.c, self.stop, self.message.emit, gains)
        elif plan is None:
            params = (w.replay_pv_vel.value(), w.replay_tool_kp.value(), w.replay_tool_kd.value(),
                      w.torque_threshold_scale.value(), w.takeover_check.isChecked())
        session = self.session
        self.retreat_info.clear()
        self.samples = 0
        self.folder = None
        self.path.setText("本次记录目录：—")
        self.count.setText("等待记录" if logging else "本次不记录六维力")
        self.stop.clear()
        self.state.setText("正在准备回放…")
        def work():
            try:
                if isinstance(plan,Task):
                    return run_fused(self.c,plan,logging,root,self.stop,self.message.emit,percent,
                                     follow=session, confirmed_empty_opening=confirmed_opening,
                                     retreat_percent=retreat_percent, zero_ft=zero_ft, dynamic_free=dynamic_free,
                                     zero_reference=reference)
                if plan is None:
                    return replay_teach(self.c,source,fingerprint,params,logging,root,self.stop,self.message.emit,zero_ft=zero_ft)
                opts = dict(mode="contact",fraction=1.,rotation_percent=percent,confirmed=True,log_wrench=logging)
                result = run_trial(self.c,plan,opts,self.stop,self.message.emit,root)
                return result != "收到停止请求"
            except Exception as exc:
                self.message.emit(("error_run",str(exc)))
                raise
        w.run_async(self.job,work)

    def cancel_job(self):
        if self.session and self.session.stage=="waiting" and not self.session.take.is_set():
            self.session.finish.set()
            self.record_retreat.setEnabled(False)
            self.take.setEnabled(False)
            self.state.setText("正在结束主端跟随，夹爪保持当前目标。")
            return
        self.stop.set()
        self.state.setText("已请求停止回放…")
