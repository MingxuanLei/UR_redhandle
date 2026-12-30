"""Offline force analysis tab. No references to the device coordinator."""
from pathlib import Path
import json

from PySide6.QtCore import Qt, QThread, QUrl, Signal, QSignalBlocker
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QLabel, QComboBox, QCheckBox, QDoubleSpinBox,
    QPushButton, QFileDialog, QListWidget, QListWidgetItem, QTableWidget,
    QTableWidgetItem, QHeaderView, QAbstractItemView, QSizePolicy, QSplitter,
)

import handle_force_analysis as analysis


class Work(QThread):
    def __init__(self, parent, fn, *args, **kw):
        super().__init__(parent)
        self.fn, self.args, self.kw = fn, args, kw
        self.error = ""

    def run(self):
        try:
            self.result = self.fn(*self.args, **self.kw)
        except Exception as e:
            self.error = str(e) or type(e).__name__


def row(layout, *widgets):
    line = QHBoxLayout()
    for widget in widgets:
        line.addWidget(widget)
    layout.addLayout(line)


def button(title, action):
    b = QPushButton(title)
    b.clicked.connect(action)
    return b


class ForcePanel(QWidget):
    activity = Signal()
    log = Signal(str)

    def __init__(self):
        super().__init__()
        self.root = analysis.TRIALS
        self.output = analysis.OUTPUT
        self.job = self.canvas = None
        self.runs = []
        box = QVBoxLayout(self)
        split = QSplitter(Qt.Horizontal)
        box.addWidget(split, 1)
        left, right = QWidget(), QWidget()
        split.addWidget(left)
        split.addWidget(right)
        split.setSizes([320, 970])
        split.setCollapsible(0, False)
        split.setCollapsible(1, False)
        controls, self.graph = QVBoxLayout(left), QVBoxLayout(right)
        controls.setContentsMargins(0, 0, 5, 0)
        self.graph.setContentsMargins(5, 0, 0, 0)
        self.source = QLabel()
        self.source.setTextFormat(Qt.PlainText)
        self.source.setMinimumWidth(180)
        self.source.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        row(controls, self.source, button("选择目录…", self.browse), button("刷新", self.scan))
        self.kind = QComboBox()
        self.kind.addItems(["全部实验", "仅静止空载", "仅回放及其他记录", "动态空载与接触对照"])
        self.kind.setToolTip("同时勾选同方向、同任务、同速度的空载和接触日志。首条匹配空载作基准，其余空载用于验证。")
        self.kind.currentIndexChanged.connect(self.scan)
        controls.addWidget(self.kind)
        self.files = QListWidget()
        self.files.setMinimumWidth(255)
        self.files.setMinimumHeight(65)
        controls.addWidget(self.files, 1)
        self.overrides = {}
        self.role = QComboBox()
        self.role.addItem("按日志识别",None)
        self.role.addItem("真实接触","contact")
        self.role.addItem("动态空载",analysis.dynamic.FREE)
        self.role.setToolTip("只修改高亮行的本次分析类型，刷新保留，关闭程序后重置。")
        self.files.currentItemChanged.connect(self.show_role)
        self.role.currentIndexChanged.connect(self.assign_role)
        row(controls,QLabel("当前行类型"),self.role)
        self.repair = QCheckBox("孤立尖峰插值")
        self.repair.setChecked(True)
        self.repair.setToolTip("只在分析副本中插值。取消后仍标记候选，三点中值、低通独立设置。")
        self.factor = QDoubleSpinBox()
        self.factor.setDecimals(1)
        self.factor.setRange(2.,12.)
        self.factor.setValue(6.)
        self.factor.setSingleStep(.5)
        self.factor.setToolTip("局部中位数绝对偏差倍数，越大越保守。阈值还受各通道下限约束。")
        row(controls,self.repair,QLabel("MAD ×"),self.factor)
        self.median = QCheckBox("三点中值")
        self.median.setChecked(True)
        self.cutoff = QDoubleSpinBox()
        self.cutoff.setDecimals(1)
        self.cutoff.setRange(0, 100)
        self.cutoff.setValue(4)
        self.cutoff.setSuffix(" Hz")
        self.cutoff.setSpecialValueText("关闭")
        self.cutoff.setSingleStep(.5)
        row(controls, self.median, QLabel("低通"), self.cutoff)
        self.relative = QCheckBox("相对夹持基线（阶段 1）")
        self.relative.setToolTip("各通道减去阶段 1 原始中位数。夹持时已有负载，不等同于空载校零。")
        controls.addWidget(self.relative)
        self.start = button("分析所选实验", self.analyze)
        controls.addWidget(self.start)
        self.table_title = QLabel("原始峰值   ·   点击阶段查看曲线")
        controls.addWidget(self.table_title)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["阶段", "帧数", "F (N)", "M (N·m)"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(25)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setMinimumHeight(112)
        self.table.currentCellChanged.connect(self.stage_changed)
        controls.addWidget(self.table, 2)
        self.save = button("导出全部结果", self.export)
        self.open = button("打开结果目录", self.open_folder)
        row(controls, self.save, self.open)
        self.group = QComboBox()
        self.view = QComboBox()
        self.group.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.group.setMinimumWidth(155)
        self.view.setMinimumWidth(178)
        selectors = QHBoxLayout()
        selectors.addWidget(QLabel("实验"))
        selectors.addWidget(self.group, 3)
        selectors.addWidget(QLabel("图表"))
        selectors.addWidget(self.view, 2)
        self.graph.addLayout(selectors)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.graph.addWidget(self.info)
        self.empty = QLabel("勾选左侧实验，点击“分析所选实验”。\n这里只读取本地日志，无需连接设备。")
        self.empty.setAlignment(Qt.AlignCenter)
        self.graph.addWidget(self.empty, 1)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.graph.addWidget(self.hint)
        self.message = QLabel()
        self.message.setTextFormat(Qt.PlainText)
        self.message.setWordWrap(True)
        box.addWidget(self.message)
        self.group.currentIndexChanged.connect(self.select_run)
        self.view.currentIndexChanged.connect(self.draw)
        self.files.itemChanged.connect(self.invalidate)
        self.relative.toggled.connect(self.invalidate)
        self.repair.toggled.connect(self.invalidate)
        self.factor.valueChanged.connect(self.invalidate)
        self.median.toggled.connect(self.invalidate)
        self.cutoff.valueChanged.connect(self.invalidate)
        self.scan()

    def invalidate(self, *_):
        self.runs = []
        self.group.clear()
        self.view.clear()
        self.table.setRowCount(0)
        self.table_title.clear()
        self.info.clear()
        self.info.setToolTip('')
        self.hint.clear()
        self.save.setEnabled(False)
        self.open.setEnabled(self.output.is_dir())
        if self.canvas:
            self.canvas.hide()
            self.toolbar.hide()
        self.empty.show()
        n = len(self.selected())
        self.start.setEnabled(n > 0)
        self.message.setText(f"已选 {n} 组，分析在内存中进行，点击导出后才另存文件。")

    def selected(self):
        return [self.files.item(i).data(Qt.UserRole) for i in range(self.files.count())
                if self.files.item(i).checkState() == Qt.Checked]

    def browse(self):
        folder = QFileDialog.getExistingDirectory(self, "选择日志根目录或单次实验目录", str(self.root))
        if folder:
            self.root = Path(folder)
            self.scan()

    def show_role(self,*_):
        item = self.files.currentItem()
        with QSignalBlocker(self.role):
            self.role.setEnabled(bool(item and item.data(Qt.UserRole+1)))
            value = self.overrides.get(item.data(Qt.UserRole)) if item else None
            self.role.setCurrentIndex(self.role.findData(value) if value else 0)

    def assign_role(self,*_):
        item = self.files.currentItem()
        if not item or not item.data(Qt.UserRole+1):
            return
        path = item.data(Qt.UserRole)
        value = self.role.currentData()
        if value:
            self.overrides[path] = value
        else:
            self.overrides.pop(path,None)
        self.render_file(item)
        self.invalidate()

    def render_file(self,item):
        path = item.data(Qt.UserRole)
        value = self.overrides.get(path)
        d = item.data(Qt.UserRole+2)
        if value and item.data(Qt.UserRole+1):
            d = "手动·"+analysis.direction(dict(mode=analysis.dynamic.AUTO,experiment_type=value,
                                                direction=item.data(Qt.UserRole+3)))
        item.setText(d+"   "+item.data(Qt.UserRole+4))
        item.setToolTip(path+"\n原始类型  "+item.data(Qt.UserRole+2))

    def scan(self):
        self.relative.setEnabled(self.kind.currentIndex() not in (1,3))
        if not self.relative.isEnabled():
            self.relative.setChecked(False)
        self.source.setText(self.root.name)
        self.source.setToolTip(str(self.root))
        paths = sorted(self.root.glob("*/trial.npz"))
        if (self.root / "trial.npz").is_file():
            paths.insert(0, self.root / "trial.npz")
        with QSignalBlocker(self.files):
            self.files.clear()
            for p in paths:
                try:
                    meta = json.loads(analysis.read_json(p.with_suffix(".json")))
                    d = analysis.direction(meta)
                except (OSError, ValueError, AttributeError):
                    d = "待检查"
                    meta = {}
                if self.kind.currentIndex() == 3 and not analysis.dynamic.kind(meta):
                    continue
                static = d == "静止空载"
                if (self.kind.currentIndex() == 1 and not static) or (self.kind.currentIndex() == 2 and static):
                    continue
                label = p.parent.name.removeprefix('static_' if static else 'fused_')
                item = QListWidgetItem()
                item.setData(Qt.UserRole,str(p))
                item.setData(Qt.UserRole+1,meta.get("mode")==analysis.dynamic.AUTO)
                item.setData(Qt.UserRole+2,d)
                item.setData(Qt.UserRole+3,meta.get("direction"))
                item.setData(Qt.UserRole+4,label)
                self.render_file(item)
                item.setCheckState(Qt.Checked)
                self.files.addItem(item)
        self.files.setCurrentRow(0)
        self.show_role()
        self.invalidate()
        if not self.files.count():
            self.message.setText("当前筛选条件下没有实验。请切换类别或选择第五栏保存日志的目录。")

    def analyze(self):
        self.begin(analysis.batch, self.selected(), overrides=self.overrides.copy(), cutoff=self.cutoff.value(),
                   repair=self.repair.isChecked(), factor=self.factor.value(),
                   median3=self.median.isChecked(), relative=self.relative.isChecked())

    def export(self):
        if self.runs:
            self.begin(analysis.export, self.runs)

    def begin(self, fn, *args, **kw):
        if self.job:
            return
        self.job = Work(self, fn, *args, **kw)
        self.job.finished.connect(self.finish)
        self.message.setText("正在分析…" if fn is analysis.batch else "正在另存统计表和图像…")
        self.setEnabled(False)
        self.activity.emit()
        self.job.start()

    def finish(self):
        worker = self.job
        self.job = None
        worker.deleteLater()
        self.setEnabled(True)
        self.activity.emit()
        if worker.error:
            self.message.setText(worker.error.splitlines()[0])
            self.log.emit("[六维力] " + worker.error)
            return
        if worker.fn is analysis.export:
            self.output = worker.result
            self.open.setEnabled(True)
            self.message.setText(f"已导出 {len(self.runs)} 组，点击“打开结果目录”查看 {self.output.name}。")
            self.log.emit(f"[六维力] {self.output}")
            return
        self.runs, failures = worker.result
        with QSignalBlocker(self.group):
            self.group.clear()
            self.group.addItems([r.label.replace("  fused_", "  ") for r in self.runs])
        paired = [i for i,r in enumerate(self.runs)
                  if r.report.get("background",{}).get("role") in ("contact","validation")]
        if paired:
            with QSignalBlocker(self.group):
                self.group.setCurrentIndex(paired[0])
        self.select_run()
        if paired:
            self.view.setCurrentIndex(self.view.findData("background"))
        self.save.setEnabled(True)
        text = f"分析完成，共 {len(self.runs)} 组。"
        models = sum(r.report.get("background",{}).get("role") == "reference" for r in self.runs)
        if models:
            text += f"背景模型 {models} 个，识别 {sum('operation' in r.report for r in self.runs)} 组。"
        if failures:
            text += f"跳过 {len(failures)} 组，请查看日志。"
            self.log.emit("[六维力] " + "\n".join(failures))
        self.message.setText(text + ("  静止结果仅供筛查，请独立确认无接触。"
            if any(r.report.get("static") for r in self.runs) else "  阶段取自回放程序，不能独立确认锁紧或滑移。"))

    def open_folder(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output)))

    def select_run(self, *_):
        if not self.runs or self.group.currentIndex() < 0:
            return
        from handle_force_charts import views
        r = self.runs[self.group.currentIndex()]
        qc = r.report["quality"]
        self.info.setText(f'{len(r.data["t_s"])} 帧   ·   {r.report["duration_s"]:.2f} s   ·   '
                          f'{qc["hz"]:.2f} Hz   ·   采样间隙 {qc["gaps"]} 处   ·   '
                          f'候选 {r.report["adaptive"]["candidates"]} 帧   ·   插值 {r.report["adaptive"]["corrected"]} 帧')
        from handle_force_diagnostics import tool_text
        self.info.setToolTip(tool_text(r.report))
        old = self.view.currentData()
        summary = r.report.get("static")
        self.table_title.setText("原始六通道 · 力 N / 力矩 N·m" if summary else "原始峰值   ·   点击阶段查看曲线")
        with QSignalBlocker(self.view), QSignalBlocker(self.table):
            self.view.clear()
            for key, label in views(r, self.runs).items():
                self.view.addItem(label, key)
            self.view.setCurrentIndex(max(0, self.view.findData(old)))
            self.table.setRowCount(0)
            self.table.setHorizontalHeaderLabels(["通道", "中位数", "标准差", "漂移"] if summary else
                                                 ["阶段", "帧数", "F (N)", "M (N·m)"])
            self.table.setRowCount(6 if summary else len(r.stats))
            if summary:
                pose = summary["pose"]
                opening = pose["opening_median"]
                gap = "未知" if opening is None else f"{opening:.3f}"
                ref = summary["reference"]
                suffix = f' · 相对 {ref["label"]} 差 {pose["reference_error_deg"]:.2f}°' if ref else ""
                self.info.setText(self.info.text()+f'\n开度 {gap} · 最大位置偏差 {pose["peak_position_mm"]:.3f} mm'
                                  f' · 最大姿态偏差 {pose["peak_angle_deg"]:.3f}°{suffix}')
                for i, ch in enumerate(summary["channels"]):
                    values = [ch["channel"][:2]] + [f'{ch["raw_"+k]:.4f}' for k in ("median","std","drift")]
                    for j, v in enumerate(values):
                        item = QTableWidgetItem(v)
                        item.setTextAlignment(Qt.AlignCenter)
                        item.setToolTip(f'原始均值 {ch["raw_mean"]:.5f} · 峰峰值 {ch["raw_peak_to_peak"]:.5f}')
                        self.table.setItem(i, j, item)
            for i, s in enumerate([] if summary else r.stats):
                for j, v in enumerate((s["stage"], str(s["count"]), f'{s["raw_F_peak"]:.2f}',
                                       f'{s["raw_M_peak"]:.3f}')):
                    item = QTableWidgetItem(v)
                    item.setTextAlignment(Qt.AlignCenter)
                    item.setToolTip(f'{s["start_s"]:.2f}–{s["end_s"]:.2f} s   原始均值 '
                                    f'{s["raw_F_mean"]:.3f} N / {s["raw_M_mean"]:.3f} N·m')
                    self.table.setItem(i, j, item)
            self.table.setCurrentCell(0, 0)
        self.draw()

    def stage_changed(self, *_):
        if not self.runs or self.runs[self.group.currentIndex()].report.get("static"):
            return
        from handle_force_charts import BASIC
        if self.view.currentData() not in BASIC:
            self.view.setCurrentIndex(0)
        else:
            self.draw()

    def draw(self, *_):
        if not self.runs or not self.view.currentData():
            return
        import handle_force_charts as charts
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
        r = self.runs[self.group.currentIndex()]
        key = self.view.currentData()
        i = max(0, self.table.currentRow())
        summary = r.report.get("static")
        phase = r.stats[i]["phase"] if not summary and i and key in charts.BASIC else None
        if key not in charts.BASIC and not summary:
            with QSignalBlocker(self.table):
                self.table.setCurrentCell(0 if key in (charts.COMPARE, charts.POSES) else
                                          next(j for j,s in enumerate(r.stats) if s["phase"] == 2), 0)
        with charts.style():
            if self.canvas is None:
                self.canvas = FigureCanvasQTAgg(charts.Figure(layout="constrained"))
                self.canvas.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
                self.toolbar = NavigationToolbar2QT(self.canvas, self, coordinates=False)
                self.graph.insertWidget(3, self.canvas, 1)
                self.graph.insertWidget(4, self.toolbar)
            self.empty.hide()
            self.canvas.show()
            self.toolbar.show()
            charts.draw(self.canvas.figure, key, r, self.runs, phase)
            self.toolbar.update()
            self.canvas.draw_idle()
        text = "候选标记仅供离线复核。夹持基线可能含接触负载，不能代替空载校零。"
        if key == "data_quality":
            qc = r.report["quality"]
            text = (f'全程超过 8 N 的 {qc["over_8N"]} 点中，'
                    f'{qc["modulo_102_4ms_in_window"]} 点在历史观察窗口内。'
                    f'主机时间未递增 {qc.get("host_non_increasing", "未知")} 次，分析使用机器人时间。')
        if key == "tracking_error":
            text = "时间匹配只用于旋转段的离线对照。偏移量包含指令和记录时序，不能用作传感器延迟。"
        elif key not in charts.BASIC:
            text = "假设力以基系表达、力矩关于 TCP。统一按 A → B 为正。角度由 TCP 估算，等效力矩仅作对比。"
            if key == charts.COMPARE and not all(x.report["geometry"] for x in self.runs if not x.report.get("static")):
                text = "至少一组缺少铰轴模型，按全程相对时间比较。"
        if key == charts.POSES:
            text = "仅比较静止组。角差相对首组，误差线为原始标准差，* 表示需复核，开度未知显示 —。"
        elif summary and key not in ("data_quality", charts.COMPARE):
            text = ("参考线仅用于筛查。位置相对中位位置，姿态相对平均朝向。"
                    if key == charts.STABILITY else
                    "漂移为末 20% 与首 20% 时间窗的中位数之差。未做空载校零或减基线。")
        from handle_force_diagnostics import caption
        if key == "spikes":
            m = r.report["multi"]
            text = f'全程单帧 {m["isolated"]} 点，边界或间隙待复核 {m["uncertain"]} 点。'
            if m["median_interval_s"] is not None:
                text += f'单帧事件间隔中位数 {m["median_interval_s"]:.3f} s。'
            text += "突变为相对两侧均值的向量差范数。同步变化仅供排查。"
        elif key in ("force_sources", "flange"):
            text = "TCP 与法兰的参考点、补偿不同，仅对照趋势。"
        elif key == "joints":
            text = "目标力矩为指令量。补偿力矩仅在静止时查询，以散点显示。"
        a = r.report["adaptive"]
        if key == "adaptive":
            text = (f'全程符合插值条件 {a["eligible"]} 帧，短片段未评估 {a["unassessed"]} 帧。'
                    '标为保留的点未插值，后续滤波仍会改变波形。')
        elif key == "concurrence":
            text = "纵轴超过 1 表示局部突变超过阈值。法兰与 TCP 共享测量信息，同步变化无法排除真实接触。"
        elif key == "periodicity":
            text = (f'全程同段相邻候选中，{a["intervals_820ms"]}/{a["interval_count"]} 对间隔在 0.82 ± 0.02 s 内。'
                    '下图为控制器时间对 102.4 ms 取余，仅供排查。')
        elif key == "bias_check":
            fit = a["flange"]
            text = ("全程法兰力中位数 " + ", ".join(f"{v:.2f}" for v in fit["median"][:3]) +
                    " N。仅检查坐标变换与信号一致性，不能据此修改工具质量。")
        bg = r.report.get("background")
        if bg:
            text = bg["message"] + " 仅旋转段，按指令角对齐。" + (
                "" if key.startswith("background") else " " + text)
        if key == "free_validation":
            text = bg["message"] + " 左列为空载实测，右列为独立空载减首组。降幅为负表示残差增大。"
        if key == "directional_models":
            refs = charts.references(self.runs)
            text = "各基准按自身指令进度建模。 " + "  ".join(
                f"{i} · {ref.path.parent.name}" for i,ref in enumerate(refs,1))
        elif key == "software_zero":
            m = r.report["compensation_rms"][0]
            radial = (f'径向 RMS {m["direct"]["Fr_N"]:.3f} → {m["software"]["Fr_N"]:.3f} N。'
                      if "Fr_N" in m["direct"] else "")
            text = (f'旋转合力 RMS，直接 {m["direct"]["F_N"]:.3f} N，校正后 {m["software"]["F_N"]:.3f} N。'
                    f"{radial}假定末段张爪无接触，接触力变小不代表更准确。")
        elif key == "operation_states":
            pieces = [f'{s["start_deg"]:.1f}°–{s["end_deg"]:.1f}°'
                      for s in r.report["operation"]["segments"] if s["code"] == 4]
            text = "直接补偿 · 切向阻力候选 " + ("、".join(pieces) or "未检出") + "。仅供复核，不判定锁紧或滑移。"
        if r.report.get("type_override") and key != "directional_models":
            text = "本次手动分类 · " + text
        self.hint.setText(" ".join(r.report["notes"] + [text]) + "\n" + caption(r.report)
                          + "  ·  悬停上方帧数查看工具参数")
