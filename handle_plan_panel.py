"""第四页只访问本地数据。无协调器引用，无设备命令。"""

from __future__ import annotations
from pathlib import Path

from PySide6.QtCore import Qt, Signal, QThread, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QWidget,
    QPushButton,
    QFormLayout,
    QVBoxLayout,
    QHBoxLayout,
    QComboBox,
    QLabel,
    QTabWidget,
    QPlainTextEdit,
    QSlider,
    QCheckBox,
    QLineEdit,
    QFileDialog,
    QScrollArea,
    QGroupBox,
    QDoubleSpinBox,
    QSizePolicy,
    QFrame,
)

from handle_task import ROOT, TASKS
import handle_plan as plan


def row(*widgets):
    layout = QHBoxLayout()
    layout.setSpacing(5)
    for widget in widgets:
        layout.addWidget(widget)
    return layout


def note(text):
    label = QLabel(text)
    label.setWordWrap(True)
    label.setTextFormat(Qt.PlainText)
    label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    return label


def spin(low, high, value, unit, step, decimals=2):
    box = QDoubleSpinBox()
    box.setRange(low, high)
    box.setDecimals(decimals)
    box.setSingleStep(step)
    box.setValue(value)
    box.setSuffix(unit)
    return box


class Job(QThread):
    progress = Signal(str)

    def __init__(self, operation, fn):
        super().__init__()
        self.operation = operation
        self.fn = fn
        self.value = None
        self.error = ""

    def run(self):
        try:
            self.value = self.fn(self.progress.emit)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class PlanPanel(QWidget):
    activity = Signal()
    log_signal = Signal(str)

    def __init__(self, source_selection):
        super().__init__()
        self.source_selection = source_selection
        self.job = self.identity = self.inputs = self.result = self.folder = None
        self.canvas = self.chart_update = None
        self.paths = ["", ""]
        self.changing = False
        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        self.sidebar = QScrollArea()
        self.sidebar.setWidgetResizable(True)
        self.sidebar.setFrameShape(QFrame.NoFrame)
        self.sidebar.setFixedWidth(382)
        layout.addWidget(self.sidebar)
        controls = QWidget()
        self.sidebar.setWidget(controls)
        left = QVBoxLayout(controls)
        left.setContentsMargins(0, 0, 5, 0)
        left.setSpacing(7)
        files = QGroupBox("1. 固定支架 · 夹持后切换")
        left.addWidget(files)
        io = QVBoxLayout(files)
        self.direction = QComboBox()
        self.direction.addItem("A → B  竖直到倾斜", "A_to_B")
        self.direction.addItem("B → A  倾斜到竖直", "B_to_A")
        io.addLayout(row(QLabel("切换方向"), self.direction))
        self.example = QPushButton("载入 12/25 实验")
        self.example.clicked.connect(self.load_example)
        existing = QPushButton("打开任务…")
        existing.clicked.connect(self.open_task)
        self.third = QPushButton("取第三栏")
        self.third.clicked.connect(self.use_selection)
        io.addLayout(row(self.example, existing, self.third))
        self.fields = []
        for i, title in enumerate(("机构模型", "A 位示教")):
            field = QLineEdit()
            field.setReadOnly(True)
            field.setPlaceholderText(("models.json", "*.npz")[i])
            btn = QPushButton(title + "…")
            if i == 1:
                self.teach_button = btn
            btn.clicked.connect(lambda _=False, k=i: self.choose(k))
            io.addLayout(row(field, btn))
            self.fields.append(field)
        self.origin = note("选择模型和 A 位或普通示教。请核实实际摆放。")
        io.addWidget(self.origin)
        self.end = QLineEdit()
        self.end.setPlaceholderText("留空取标记或末段")
        self.end.textChanged.connect(self.reset_check)
        io.addLayout(row(QLabel("夹稳窗口结束 (s)"), self.end))
        self.confirm = QCheckBox("确认同一摆放，所选窗口已夹稳 A 位")
        self.confirm.toggled.connect(self.invalidate)
        io.addWidget(self.confirm)
        self.inspect = QPushButton("检查数据并提取夹持参考")
        self.inspect.clicked.connect(self.check)
        io.addWidget(self.inspect)
        settings = QGroupBox("2. 离线轨迹参数")
        left.addWidget(settings)
        form = QFormLayout(settings)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.mode = QComboBox()
        for key, name in plan.MODES.items():
            self.mode.addItem(name, key)
        self.mode.currentIndexChanged.connect(self.reset_plan)
        form.addRow("机构模型", self.mode)
        self.duration = spin(1, 60, 6, " s", 0.5)
        self.interval = spin(4, 50, 8, " ms", 1, 0)
        form.addRow("时长 / 间隔", row(self.duration, self.interval))
        self.custom = QCheckBox("自定义速度、加速度、加加速度筛查值")
        form.addRow(self.custom)
        self.limits = QWidget()
        group = QFormLayout(self.limits)
        group.setContentsMargins(0, 0, 0, 0)
        self.speed = spin(0.01, 10, 1, " rad/s", 0.1)
        self.accel = spin(0.01, 100, 3, " rad/s²", 0.2)
        self.jerk = spin(0.01, 500, 20, " rad/s³", 1)
        for title, editor in (("速度", self.speed), ("加速度", self.accel), ("加加速度", self.jerk)):
            group.addRow(title, editor)
        for editor in (self.duration, self.interval, self.speed, self.accel, self.jerk):
            editor.valueChanged.connect(self.reset_plan)
        self.limits.hide()
        form.addRow(self.limits)
        self.custom.toggled.connect(self.limits.setVisible)
        self.custom.toggled.connect(self.reset_plan)
        self.run_btn = QPushButton("生成并验证 A → B")
        self.run_btn.clicked.connect(self.calculate)
        self.run_btn.setStyleSheet(
            "QPushButton:enabled {font-weight:600;padding:6px;}"
        )
        left.addWidget(self.run_btn)
        self.save = QPushButton("另存离线结果")
        self.save.clicked.connect(self.persist)
        self.open = QPushButton("打开结果目录")
        self.open.clicked.connect(self.show_folder)
        left.addLayout(row(self.save, self.open))
        self.message = note("只做离线计算，不控制设备。")
        left.addWidget(self.message)
        left.addStretch(1)

        right = QVBoxLayout()
        layout.addLayout(right, 1)
        self.summary = note("等待输入   |   保留起始位实际关节角、TCP 和夹爪开度")
        self.summary.setStyleSheet("font-weight:600; padding:5px")
        right.addWidget(self.summary)
        self.tabs = QTabWidget()
        right.addWidget(self.tabs, 1)
        page = QWidget()
        self.tabs.addTab(page, "轨迹与示教")
        plot = QVBoxLayout(page)
        self.views = QComboBox()
        self.views.setMinimumWidth(155)
        self.views.currentIndexChanged.connect(self.draw)
        self.home = QPushButton("重置视图")
        self.home.clicked.connect(self.draw)
        self.cursor = QLabel()
        head = row(self.views, self.home, self.cursor)
        head.addStretch()
        plot.addLayout(head)
        self.graph = QVBoxLayout()
        plot.addLayout(self.graph, 1)
        self.empty = note(
            "从左侧载入实验，检查起始夹持，然后生成轨迹。\n\n可拖动三维视图旋转观察，使用下方滑块查看任意时刻。"
        )
        self.empty.setAlignment(Qt.AlignCenter)
        self.graph.addWidget(self.empty)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(self.update_cursor)
        plot.addWidget(self.slider)
        self.detail = note("")
        plot.addWidget(self.detail)
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.tabs.addTab(self.report, "检查报告与模型差异")
        self.caution = note(
            "仅供离线研究。未核实真实铰轴、碰撞、滑移或机械限位。生成的文件不可用于 PV 回放。"
        )
        self.caution.setStyleSheet("font-weight:bold; padding:6px")
        right.addWidget(self.caution)
        self.direction.currentIndexChanged.connect(self.change_direction)
        self.invalidate()

    def set_message(self, text, error=False):
        self.message.setStyleSheet("font-weight:bold;" if error else "")
        self.message.setText(text)
        if error:
            self.log_signal.emit("[离线] " + text)

    def refresh(self):
        free = self.job is None
        self.sidebar.setEnabled(free)
        self.tabs.setEnabled(free)
        self.inspect.setEnabled(bool(self.identity and self.confirm.isChecked()))
        self.run_btn.setEnabled(self.inputs is not None)
        self.save.setEnabled(self.result is not None)
        self.open.setEnabled(self.folder is not None)
        self.home.setEnabled(self.inputs is not None)
        self.views.setEnabled(self.inputs is not None)
        self.slider.setEnabled(
            self.result is not None and self.views.currentData() not in ("teach", "models")
        )

    def reset_plan(self, *_):
        if self.changing:
            return
        self.result = self.folder = None
        self.chart_update = None
        self.views.blockSignals(True)
        self.views.clear()
        if self.inputs is not None:
            self.views.addItem("夹持窗口", "teach")
        self.views.blockSignals(False)
        self.report.clear()
        self.detail.clear()
        self.cursor.clear()
        if self.canvas:
            self.canvas.hide()
        self.empty.show()
        self.caution.setText("仅离线分析，未核实真实铰轴、碰撞、滑移或机械限位。文件不可用于 PV 回放。")
        if self.inputs is not None:
            self.present_check()
        else:
            self.summary.setText("等待检查   |   确认实际夹持窗口与两份文件来源")
        self.refresh()

    def invalidate(self, *_):
        self.inputs = None
        self.reset_plan()

    def reset_check(self, *_):
        if self.changing:
            return
        known = bool(
            self.identity and self.identity["user_confirmed_pair"] and not self.end.text().strip()
        )
        self.confirm.setChecked(known)
        self.confirm.setEnabled(bool(self.identity))
        self.invalidate()
        self.set_message(
            "已按本次实验的原始文件及末段夹持确认配对。"
            if known
            else f"请核对同一摆放和 {self.direction.currentData()[0]} 位夹持，再检查数据。"
        )

    def assign(self, model, teach, end=None):
        self.changing = True
        self.paths = [str(model or ""), str(teach or "")]
        self.identity = None
        self.end.setText("" if end is None else str(end))
        for path, field in zip(self.paths, self.fields):
            field.setText(Path(path).name if path else "")
            field.setToolTip(path)
        self.changing = False
        self.origin.setText(f"请选择双向模型和 {self.direction.currentData()[0]} 位示教。")
        self.reset_check()
        if not all(self.paths):
            return
        try:
            i = plan.identify(*self.paths, self.direction.currentData())
            self.identity = i
            self.origin.setText(
                f"{self.direction.currentData()[0]} 位示教   ·   {i['kind']}   ·   {i['duration_s']:.3f} s"
            )
            self.reset_check()
        except Exception as exc:
            self.set_message(str(exc), True)

    def change_direction(self, *_):
        direction = self.direction.currentData()
        start = direction[0]
        self.teach_button.setText(f"{start} 位示教…")
        self.confirm.setText(f"确认同一摆放，所选窗口已夹稳 {start} 位")
        self.run_btn.setText("生成并验证 " + direction.replace("_to_", " → "))
        self.assign(self.paths[0], None)

    def load_example(self):
        teach = plan.EXAMPLE[1] if self.direction.currentData() == "A_to_B" else plan.B_TEACH
        self.assign(plan.EXAMPLE[0], teach)

    def use_selection(self):
        start = self.direction.currentData()[0]
        paths, end = self.source_selection(start)
        if not paths:
            self.set_message("第三栏尚未选择模型或示教。", True)
            return
        self.assign(paths.get("model"), paths.get(start), end)

    def choose(self, i):
        name, pattern = (
            ("handle_motion_results", "模型 (models.json)"),
            ("teach_records", "示教 (*.npz)"),
        )[i]
        path, _ = QFileDialog.getOpenFileName(self, "选择模型或示教", str(ROOT / name), pattern)
        if path:
            paths = self.paths.copy()
            paths[i] = path
            self.assign(*paths)

    def open_task(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择已保存的实验任务", str(TASKS if TASKS.exists() else ROOT), "任务 (task.json)"
        )
        if path:
            try:
                self.assign(*plan.from_task(path, self.direction.currentData()))
            except Exception as exc:
                self.set_message(str(exc), True)

    def start(self, operation, fn):
        if self.job is not None:
            return
        self.job = Job(operation, fn)
        self.job.progress.connect(self.set_message)
        self.job.finished.connect(self.finished)
        self.set_message(operation + "中…")
        self.refresh()
        self.activity.emit()
        self.job.start()

    def finished(self):
        job = self.job
        self.job = None
        job.deleteLater()
        try:
            if job.error:
                self.set_message(job.error, True)
            elif job.operation == "夹持检查":
                self.inputs = job.value
                self.reset_plan()
                self.log_signal.emit("[离线] " + self.summary.text())
            elif job.operation == "轨迹生成":
                self.result = job.value
                self.present_plan()
                self.log_signal.emit("[离线] " + self.summary.text())
            else:
                self.folder = job.value
                self.set_message(f"已保存到 {self.folder.name}")
                self.log_signal.emit(f"[离线] 保存到 {self.folder}")
        except Exception as exc:
            self.set_message(f"页面显示异常，{exc}", True)
        finally:
            self.refresh()
            self.activity.emit()

    def check(self):
        try:
            value = self.end.text().strip()
            end = float(value) if value else None
        except ValueError:
            self.set_message("请输入示教中的结束秒数或留空。", True)
            return
        self.invalidate()
        identity = self.identity
        confirmed = self.confirm.isChecked()
        self.start("夹持检查", lambda progress: plan.inspect_pair(identity, end, confirmed))

    def present_check(self):
        g = self.inputs["grasp"]
        q = g["quality"]
        self.summary.setText(
            f"{g['state']} 位稳定窗口 {g['window_s'][0]:.3f}–{g['window_s'][1]:.3f} s    帧 {g['reference_index']}    开度 {g['gripper_open']:.4f}"
        )
        self.report.setPlainText(
            "\n".join(
                [
                    self.summary.text(),
                    *self.inputs["model"]["summary"],
                    f"最大关节极差 {q['joint_span_rad']:.6f} rad    开度极差 {q['opening_span']:.5f}",
                    f"同步有效率 {q['valid_fraction']:.1%}    位置变化 {q['tcp_span_mm']:.4f} mm    姿态变化 {q['tcp_rotation_deg']:.4f}°",
                    "参考关节角 (rad)    " + "  ".join(f"{x:.6f}" for x in g["ur_q_rad"]),
                    "实际 TCP (m / rad)    " + "  ".join(f"{x:.6f}" for x in g["actual_tcp_m_rad"]),
                    *plan.display_warnings(self.inputs["warnings"]),
                ]
            )
        )
        self.set_message(
            f"夹持参考有效。TCP 位置范围 {q['tcp_span_mm']:.3f} mm，姿态变化 {q['tcp_rotation_deg']:.3f}°。"
        )
        self.tabs.setCurrentIndex(0)
        self.draw()

    def calculate(self):
        extra = (
            [w.value() for w in (self.speed, self.accel, self.jerk)] if self.custom.isChecked() else []
        )
        cfg = plan.Settings(self.mode.currentData(), self.duration.value(), self.interval.value(), *extra)
        inputs = self.inputs
        self.reset_plan()
        self.start("轨迹生成", lambda progress: plan.generate(inputs, cfg, progress))

    def present_plan(self):
        import handle_charts as charts

        r = self.result["report"]
        a = r["axis"]
        m = r["metrics"]
        selected = a["models"][a["selected"]]
        self.summary.setText(
            f"逆解 {m['ik_solved']}/{m['samples']}    转角 {selected['angle_deg']:.2f}°    TCP 半径 {m['tcp_radius_mm']:.2f} mm    "
            + ("数值筛查通过" if not r["checks_failed"] else "筛查超限 · 见报告")
        )
        self.report.setPlainText(plan.describe(self.result))
        self.views.blockSignals(True)
        self.views.clear()
        for k, text in charts.VIEWS.items():
            self.views.addItem(text, k)
        self.views.blockSignals(False)
        self.slider.blockSignals(True)
        self.slider.setRange(0, m["samples"] - 1)
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.tabs.setCurrentIndex(0)
        delta = max(a["feature_angle_gaps_deg"])
        self.caution.setText(
            f"转角需复核。近端与质心最大差 {delta:.2f}°，正反向近端预测终点相差 {a['proximal_tcp_disagreement_mm']:.2f} mm。未验证碰撞和实机执行。"
        )
        self.set_message("仅在内存中生成。可切换图表、拖动滑块，或另存报告和图像。")
        self.draw()

    def draw(self, *_):
        key = self.views.currentData()
        if not key or self.inputs is None:
            return
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        import handle_charts as charts

        with charts.style():
            if self.canvas is None:
                self.canvas = FigureCanvasQTAgg(Figure(figsize=(7.6, 4.8), layout="constrained"))
                self.canvas.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
                self.graph.addWidget(self.canvas, 1)
            self.empty.hide()
            self.canvas.show()
            self.chart_update = charts.draw(
                self.canvas.figure, key, self.result or {"inputs": self.inputs}, self.slider.value()
            )
            self.update_cursor()
            self.canvas.draw_idle()
        self.refresh()

    def update_cursor(self, *_):
        if not self.result or self.views.currentData() in ("teach", "models"):
            self.cursor.clear()
            self.detail.clear()
            return
        i = self.slider.value()
        d = self.result["arrays"]
        if self.chart_update:
            self.chart_update(i)
        self.cursor.setText(
            f"第 {i+1} 点    {d['time_s'][i]:.3f} s    {d['theta_rad'][i]*180/3.141592653589793:.2f}°"
        )
        self.detail.setText(
            "关节 (rad)    "
            + "   ".join(f"{x:.4f}" for x in d["q_rad"][i])
            + "\nTCP (mm)    "
            + "   ".join(f"{x*1000:.2f}" for x in d["target_base_tcp_m"][i, :3, 3])
        )
        self.canvas.draw_idle()

    def persist(self):
        from handle_charts import save_plots

        result = self.result
        self.start("离线导出", lambda progress: plan.export(result, figures=save_plots))

    def show_folder(self):
        if self.folder:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.folder)))
