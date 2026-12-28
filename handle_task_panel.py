"""实验数据与任务管理页面。所有结果由操作者复核后保存，不加载进回放。"""

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget,
    QGridLayout,
    QGroupBox,
    QLabel,
    QCheckBox,
    QHBoxLayout,
    QVBoxLayout,
    QPushButton,
    QLineEdit,
    QPlainTextEdit,
    QFileDialog,
    QMessageBox,
)

import handle_task as task


def vec(values, digits=4):
    return "   ".join(f"{x:.{digits}f}" for x in values)


class TaskPanel(QWidget):
    log_signal = Signal(str)
    task_loaded = Signal()

    def __init__(self, locked):
        super().__init__()
        self.locked = locked
        self.paths, self.names, self.ends = {}, {}, {}
        self.checked = None
        layout = QVBoxLayout(self)
        group = QGroupBox("1. 选择机构模型与夹持示教")
        layout.addWidget(group)
        grid = QGridLayout(group)
        grid.setColumnStretch(1, 1)
        for i, (key, name) in enumerate((("model", "机构模型"), ("A", "A 位夹持"), ("B", "B 位夹持"))):
            grid.addWidget(QLabel(name), i, 0)
            field = QLineEdit()
            field.setReadOnly(True)
            field.setPlaceholderText(
                "拟合后自动填入，也可手动选择 models.json"
                if not i
                else f"选择 {key} 状态的 .npz，可暂时留空"
            )
            self.names[key] = field
            grid.addWidget(field, i, 1)
            choose = QPushButton("选择文件…")
            choose.clicked.connect(lambda _=False, k=key: self.choose(k))
            grid.addWidget(choose, i, 2)
            clear = QPushButton("移除")
            clear.clicked.connect(lambda _=False, k=key: self.assign(k, ""))
            grid.addWidget(clear, i, 3)
            if i:
                end = QLineEdit()
                end.setPlaceholderText("自动取标记或末段")
                end.setMaximumWidth(168)
                end.textChanged.connect(self.invalidate)
                self.ends[key] = end
                grid.addWidget(end, i, 4)
            else:
                grid.addWidget(QLabel("稳定窗口结束时刻（秒）"), i, 4)
        help_text = QLabel(
            "两个方向共用一组拟合结果。A 位示教供 A → B 使用，B 位示教供 B → A 使用。"
            "只检查选定时刻之前的 0.5 秒，手动输入以示教时间戳为准。"
        )
        help_text.setWordWrap(True)
        grid.addWidget(help_text, 3, 0, 1, 5)
        bar = QHBoxLayout()
        layout.addLayout(bar)
        for text, slot in (("检查数据与夹持窗口", self.inspect), ("打开已有任务…", self.load)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            bar.addWidget(b)
        bar.addStretch()
        self.summary = QLabel("待检查")
        bar.addWidget(self.summary)
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setPlaceholderText(
            "在这里核对双向拟合误差、夹持位姿、实际开度和稳定窗口。"
            "\n支持分批选择模型与示教。请核实支架摆放、工具和 TCP 设置一致。"
        )
        layout.addWidget(self.report, 1)
        self.confirm = QCheckBox("我已核对 A/B 对应状态、支架固定位置、手眼标定、活动 TCP、实际夹持与各文件来源一致")
        self.confirm.toggled.connect(self.set_ready)
        layout.addWidget(self.confirm)
        bottom = QHBoxLayout()
        layout.addLayout(bottom)
        self.out = QLabel("任务仅用于离线分析。保存不会启动机械臂或生成可执行轨迹。")
        self.out.setWordWrap(True)
        self.out.setTextInteractionFlags(Qt.TextSelectableByMouse)
        bottom.addWidget(self.out, 1)
        self.save = QPushButton("另存为新任务")
        self.save.clicked.connect(self.persist)
        bottom.addWidget(self.save)
        self.invalidate()
        self.setEnabled(not locked)

    def invalidate(self):
        self.checked = None
        self.confirm.setChecked(False)
        self.confirm.setEnabled(False)
        self.save.setEnabled(False)
        self.summary.setText("待检查")
        self.report.clear()
        self.out.setText("任务仅用于离线分析。保存不会启动机械臂或生成可执行轨迹。")

    def set_ready(self, checked):
        self.save.setEnabled(checked and not self.locked and self.checked is not None)

    def reset(self):
        for k in self.names:
            self.assign(k, "")

    def assign(self, key, path):
        self.invalidate()
        if path:
            self.paths[key] = str(Path(path).resolve())
        else:
            self.paths.pop(key, None)
        self.names[key].setText(self.paths.get(key, ""))
        self.names[key].setToolTip(self.paths.get(key, ""))
        if key in self.ends:
            self.ends[key].clear()
        if path:
            self.log_signal.emit(f"[实验] {key} 已选 {Path(path).name}，请复核后保存。")

    def choose(self, key):
        folder, filt = (
            ("handle_motion_results", "拟合结果 (models.json)")
            if key == "model"
            else ("teach_records", "示教记录 (*.npz)")
        )
        base = task.ROOT / folder
        path, _ = QFileDialog.getOpenFileName(
            self, "选择同一摆放下的实验文件", str(base if base.exists() else task.ROOT), filt
        )
        if path:
            self.assign(key, path)

    def read(self):
        ends = {k: float(v.text()) for k, v in self.ends.items() if k in self.paths and v.text().strip()}
        return task.review(self.paths, ends=ends)

    def inspect(self):
        self.invalidate()
        try:
            self.display(self.read())
        except Exception as exc:
            self.summary.setText("检查未通过")
            self.report.setPlainText(f"请检查所选模型、示教状态和结束时刻。\n\n{exc}")
            self.log_signal.emit(f"[实验] 未通过检查 · {exc}")

    def display(self, data):
        model = data["mechanism"]
        lines = [
            "近端红色特征 · UR 基坐标系",
            *model["summary"],
            "以上为视觉特征的圆弧参数，不能直接当作 TCP 轨迹。",
        ]
        notes = list(model["notes"])
        for k, g in data["grasps"].items():
            a, b = g["window_s"]
            method = {"manual": "手动", "tail": "末段", "marker": "标记"}[g["method"]]
            q = g["quality"]
            lines.extend(
                [
                    "",
                    f"{k} 位    {method} {a:.3f}–{b:.3f} s    {g['sample_count']} 帧"
                    f"    参考帧 {g['reference_index']}    开度 {g['gripper_open']:.4f}",
                    f"关节角（rad）  {vec(g['ur_q_rad'])}",
                    f"最大关节极差 {q['joint_span_rad']:.5f} rad    开度极差 {q['opening_span']:.4f}",
                ]
            )
            if g["actual_tcp_m_rad"]:
                lines.extend(
                    [
                        f"TCP（m / rad）  {vec(g['actual_tcp_m_rad'],5)}",
                        f"同步有效 {q['valid_fraction']:.1%}    位置范围 {q['tcp_span_mm']:.3f} mm"
                        f"    姿态变化 {q['tcp_rotation_deg']:.3f}°",
                    ]
                )
            if g["tcp_offset_m_rad"]:
                lines.append("手填 TCP 偏置（m / rad）  " + vec(g["tcp_offset_m_rad"], 5))
            notes.extend(g["notes"])
        missing = [k for k in "AB" if k not in data["grasps"]]
        if missing:
            notes.append(f"缺少 {'、'.join(missing)} 位示教，本次只保存现有数据。")
        if notes:
            lines.extend(["", "须复核", *["• " + n for n in notes]])
        lines.extend(["", "静止不代表已经夹紧。请结合现场确认手柄没有滑动、松开或被遮挡。"])
        self.checked = data
        self.report.setPlainText("\n".join(lines))
        self.summary.setText(f"已检查 {len(data['grasps'])} 个夹持状态，待人工复核")
        self.confirm.setEnabled(not self.locked)

    def persist(self):
        if self.locked or not self.checked or not self.confirm.isChecked():
            return
        try:
            current = self.read()
            if current != self.checked:
                self.invalidate()
                raise ValueError("文件已变化，请重新检查。")
            path = task.write_task(current)
            self.confirm.setChecked(False)
            self.out.setText(f"已保存    {path}")
            self.summary.setText("已保存离线任务")
            self.log_signal.emit(f"[实验] 已保存 {path}")
        except Exception as exc:
            QMessageBox.warning(self, "保存失败", str(exc))

    def load(self):
        if self.locked:
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "打开任务",
            str(task.TASKS if task.TASKS.exists() else task.ROOT),
            "实验任务 (task.json)",
        )
        if not path:
            return
        try:
            _, paths, ends, data = task.open_task(path)
            if (
                QMessageBox.question(
                    self,
                    "载入实验任务",
                    "将替换第三栏选择，并清除已加载的规划和回放。原始文件会保留。继续吗？",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No,
                )
                != QMessageBox.Yes
            ):
                return
            self.task_loaded.emit()
            self.reset()
            for k, v in paths.items():
                self.assign(k, v)
            for k, v in ends.items():
                self.ends[k].setText(str(v))
            self.display(data)
            self.out.setText(f"已打开    {path}")
        except Exception as exc:
            QMessageBox.warning(self, "无法打开任务", str(exc))
