# -*- coding: utf-8 -*-
"""D435i 手柄运动采集及双向拟合。--preview-only 在界面和后台同时禁用 UR、录制及拟合。"""
from __future__ import annotations

import argparse
from handle_capture_io import FrameReader, read_capture
from datetime import datetime
import json
import math
from pathlib import Path
from queue import Empty, Queue
import sys
import threading
import time

import cv2
import numpy as np
from PySide6.QtCore import QProcess, QProcessEnvironment, QRect, Qt, QThread, QTimer, Signal, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

import record_handle_motion as rec
from red_view import detect_red_handle

ROOT = Path(__file__).resolve().parent
FIT = ROOT / "fit_handle_motion_3d.py"
DIRECTIONS = ("A_to_B", "B_to_A")
LABELS = ("A → B", "B → A")
# Leave space above A and to the right of B for the repositioned fixture.
DEFAULT_ROI = (300, 8, 340, 250)
DEFAULT_SEED = (450, 210)
W, H = rec.IMAGE_SIZE

STYLE = """
QWidget { color:#1b3547; font-size:14px; }
QMainWindow, QDialog, QWidget#base { background:#eef3f6; }
QFrame#panel { background:white; border:1px solid #dce5eb; border-radius:3px; }
QLabel#title { font-size:21px; font-weight:700; color:#102f44; }
QLabel#section { font-size:14px; font-weight:700; }
QLabel#muted { font-size:13px; color:#546e80; }
QLabel#tag { background:#e2f4f1; color:#08695f; padding:6px 11px; border-radius:3px; font-weight:600; }
QLabel#warning { background:#fff2de; color:#925211; padding:7px; border-radius:3px; }
QLabel#note { font-size:13px; color:#345668; background:#eaf2f7; padding:5px; border-radius:7px; }
QLabel#rec { background:#fee7e7; color:#b62639; padding:6px 11px; border-radius:3px; }
QPushButton,QLineEdit,QSpinBox,QComboBox,QPlainTextEdit {
 background:#fff; border:1px solid #cddbe3; border-radius:3px; padding:4px 7px; min-height:20px; }
QPushButton { font-weight:600; }
QPushButton:hover { background:#eff7f8; border-color:#79b3b4; }
QPushButton:pressed { background:#dbeff1; }
QPushButton:checked, QPushButton#primary { color:white; background:#236299; border-color:#236299; }
QPushButton:checked:hover,QPushButton#primary:hover { background:#09685f; }
QPushButton#record { background:#c33b47; border-color:#c33b47; color:white; min-height:25px; }
QPushButton#record:hover { background:#a82638; }
QPushButton:disabled,QPushButton#primary:disabled,QPushButton#record:disabled,
QComboBox:disabled,QSpinBox:disabled,QLineEdit:disabled { background:#edf1f4; border-color:#e1e8ed; color:#879ba9; }
QLineEdit:focus,QSpinBox:focus,QComboBox:focus { border:1px solid #158a84; }
QComboBox#captureChoice { font-size:15px; }
QComboBox#captureChoice QFrame { background-color:white; }
QComboBox#captureChoice QAbstractItemView {
 background-color:white; color:#172b3a; border:1px solid #aabcc9; outline:0;
 selection-background-color:#dbeeff; selection-color:#102638; font-size:15px; }
QComboBox#captureChoice QAbstractItemView::item { min-height:30px; padding-left:5px; }
QComboBox#captureChoice QAbstractItemView::item:selected,
QComboBox#captureChoice QAbstractItemView::item:hover { background-color:#dbeeff; color:#102638; }
QScrollArea { border:none; background:transparent; }
QScrollBar:vertical { background:transparent; width:8px; }
QScrollBar::handle:vertical { background:#bfd0db; border-radius:4px; min-height:25px; }
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical { height:0; }
QSlider::groove:horizontal { height:5px; background:#dce6eb; border-radius:2px; }
QSlider::handle:horizontal { background:#236299; width:15px; margin:-5px 0; border-radius:7px; }
QToolTip { color:white; background:#213f50; padding:5px; }
"""


def label(text, role="", wrap=False):
    w = QLabel(text)
    w.setObjectName(role)
    w.setTextFormat(Qt.PlainText)
    w.setWordWrap(wrap)
    if wrap:
        w.setMinimumWidth(0)
        w.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
    return w


def button(text, slot=None, role=""):
    w = QPushButton(text)
    w.setObjectName(role)
    w.setCursor(Qt.PointingHandCursor)
    w.setAutoDefault(False)
    if slot:
        w.clicked.connect(slot)
    return w


def row(*items):
    box = QHBoxLayout()
    box.setSpacing(8)
    for item in items:
        if item is None:
            box.addStretch()
        else:
            box.addWidget(item)
    return box


def panel():
    w = QFrame()
    w.setObjectName("panel")
    box = QVBoxLayout(w)
    box.setContentsMargins(16, 14, 16, 14)
    box.setSpacing(10)
    return w, box


def spin(lo, hi, val):
    w = QSpinBox()
    w.setRange(lo, hi)
    w.setValue(val)
    w.setKeyboardTracking(False)
    return w


def choices(*values):
    w = QComboBox()
    w.addItems(values)
    return w


def capture_choices(*values):
    w = QComboBox()
    w.setObjectName("captureChoice")
    # Keep the popup rows on the same light palette as the control in Windows dark mode.
    w.setView(QListView(w))
    w.addItems(values)
    return w


def open_path(path):
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


class Camera(QThread):
    """The worker owns all SDK handles. Preview has a single replaceable frame, no disk writer."""

    event = Signal(str, object)

    def __init__(self, opts, preview_only):
        super().__init__()
        self.opts = opts
        self.preview_only = preview_only
        self.gate = rec.StationaryGate(not opts.camera_only and opts.tcp_pose is None)
        self.quit_requested = threading.Event()
        self.commands = Queue()
        self.latest = None

    def run(self):
        pipeline = robot = take = None
        error = ""
        try:
            import pyrealsense2 as rs

            opts = self.opts
            if not len(rs.context().query_devices()):
                raise RuntimeError("未检测到 RealSense，请检查 USB 连接并关闭其他占用相机的程序。")
            config = rs.config()
            if opts.serial:
                config.enable_device(opts.serial)
            config.enable_stream(rs.stream.color, W, H, rs.format.bgr8, opts.fps)
            config.enable_stream(rs.stream.depth, W, H, rs.format.z16, opts.fps)
            pipe = rs.pipeline()
            profile = pipe.start(config)
            pipeline = pipe
            align = rs.align(rs.stream.color)
            cam = rec.camera_metadata(rs, profile)
            try:
                mount, ip = rec.resolve_mounting(opts, cam["serial"])
                calibration_error = ""
            except Exception as exc:
                mount, ip, calibration_error = {}, None, str(exc)
            live = not opts.camera_only and opts.tcp_pose is None
            lut = rec.depth_preview_levels(cam["depth_scale_m_per_unit"])
            last = tick = time.monotonic()
            frames, rate, started, notified = 0, 0.0, 0.0, False
            while not self.quit_requested.is_set():
                frame = rec.get_frame(pipe, align)
                now = time.monotonic()
                if robot:
                    robot.check()
                if frame is None:
                    if now - last > 3.0:
                        raise RuntimeError("连续 3 秒未收到完整 RGB-D 帧，检查 USB 连接。")
                    continue
                if self.quit_requested.is_set():
                    break
                last = now
                frames += 1
                if now - tick >= 0.6:
                    rate, tick, frames = frames / (now - tick), now, 0
                if not notified:
                    self.event.emit("camera", (cam, mount, ip, calibration_error))
                    notified = True
                try:
                    cmd, arg = self.commands.get_nowait()
                except Empty:
                    cmd, arg = "", None
                if cmd and self.preview_only:
                    raise RuntimeError("仅预览模式已锁定。")
                if cmd == "connect" and ip and robot is None:
                    try:
                        robot = rec.RobotReader(ip, self.gate).__enter__()
                    except Exception as exc:
                        self.event.emit("connect_failed", str(exc))
                    else:
                        self.event.emit("connected", ip)
                    last = tick = time.monotonic()
                    frames = 0
                    continue
                if cmd == "start" and take is None:
                    if calibration_error or (live and robot is None):
                        raise RuntimeError("请先检查手眼标定与 UR 连接。")
                    if robot:
                        robot.check()
                    reason = self.gate.begin()
                    if reason:
                        self.event.emit("denied", reason)
                        continue
                    take = rec.Recording(opts.output, arg, cam, mount, robot)
                    started = now
                    self.event.emit("recording", take.directory)
                if take is not None:
                    index = take.append(frame)
                    if cmd == "mark":
                        take.mark(index, arg)
                        self.event.emit("mark", (index, arg))
                    if cmd == "stop" or self.gate.reason():
                        reason = self.gate.end()
                        done, take = take, None
                        if reason:
                            self.event.emit("interrupting", reason)
                            done.finish("interrupted", reason)
                            self.event.emit("interrupted", (done.directory, reason))
                        else:
                            done.finish("complete")
                            self.event.emit("saved", (done.directory, done.metadata))
                        last = tick = time.monotonic()
                        frames = 0
                self.latest = (
                    frame,
                    lut,
                    rate,
                    take.frame_count if take else 0,
                    now - started if take else 0,
                )
        except Exception as exc:
            error = str(exc) or type(exc).__name__
        finally:
            if take is not None:
                try:
                    take.finish("error" if error else "interrupted", error)
                except Exception as exc:
                    error += f"  收尾失败 {exc}"
            for stop in (pipeline.stop if pipeline else None, robot.close if robot else None):
                if stop:
                    try:
                        stop()
                    except Exception as exc:
                        error += f"  {exc}"
            if error:
                self.event.emit("error", error)


class View(QWidget):
    """Use original pixel coordinates even when the preview is scaled or letterboxed."""

    changed = Signal()

    def __init__(self):
        super().__init__()
        self.setMinimumSize(310, 230)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.roi, self.seed = DEFAULT_ROI, DEFAULT_SEED
        self.image = QImage()
        self.drag = None
        self.overlay = True
        self.editable = True
        self.placeholder = "等待开启相机"
        self.hint = "预览不会录制或连接机械臂"

    def display(self, bgr):
        if bgr is None:
            self.image = QImage()
        else:
            self.image = QImage(
                bgr.data, bgr.shape[1], bgr.shape[0], bgr.strides[0], QImage.Format_BGR888
            ).copy()
        self.update()

    def target(self):
        size = self.image.size().scaled(self.size(), Qt.KeepAspectRatio)
        return QRect(
            (self.width() - size.width()) // 2,
            (self.height() - size.height()) // 2,
            size.width(),
            size.height(),
        )

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#102937"))
        if self.image.isNull():
            p.setPen(QColor("#e6f2f5"))
            p.setFont(QFont("Microsoft YaHei UI", 15, QFont.Bold))
            p.drawText(self.rect().translated(0, -16), Qt.AlignCenter, self.placeholder)
            p.setFont(QFont("Microsoft YaHei UI", 10))
            p.setPen(QColor("#99b8c7"))
            p.drawText(self.rect().translated(0, 18), Qt.AlignCenter, self.hint)
            return
        r = self.target()
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.drawImage(r, self.image)
        if not self.overlay:
            return
        p.translate(r.topLeft())
        p.scale(r.width() / W, r.height() / H)
        p.setClipRect(0, 0, W, H)
        p.setPen(QPen(QColor("#32eacd"), 2, Qt.DashLine))
        p.drawRect(self.drag if self.drag is not None else QRect(*self.roi))
        x, y = self.seed
        for width, color in [(5, "#1b3246"), (2, "#ffdf58")]:
            p.setPen(QPen(QColor(color), width))
            p.drawLine(x - 9, y, x + 9, y)
            p.drawLine(x, y - 9, x, y + 9)

    def pixel(self, event):
        r = self.target()
        p = event.position().toPoint()
        return (
            min(W - 1, max(0, (p.x() - r.x()) * W // max(1, r.width()))),
            min(H - 1, max(0, (p.y() - r.y()) * H // max(1, r.height()))),
        )

    def mousePressEvent(self, e):
        if (
            self.image.isNull()
            or not self.overlay
            or not self.editable
            or not self.target().contains(e.position().toPoint())
        ):
            return
        if e.button() == Qt.RightButton:
            self.seed = self.pixel(e)
            self.changed.emit()
        elif e.button() == Qt.LeftButton:
            self.start = self.pixel(e)
            self.drag = QRect(*self.start, 1, 1)
        self.update()

    def mouseMoveEvent(self, e):
        if self.drag is not None:
            x, y = self.start
            u, v = self.pixel(e)
            self.drag = QRect(min(x, u), min(y, v), abs(x - u) + 1, abs(y - v) + 1)
            self.update()

    def mouseReleaseEvent(self, e):
        if self.drag is not None and e.button() == Qt.LeftButton:
            self.mouseMoveEvent(e)
            if self.editable and min(self.drag.width(), self.drag.height()) >= 12:
                self.roi = self.drag.getRect()
                self.changed.emit()
            self.drag = None
            self.update()


class Settings(QDialog):
    def __init__(self, owner, opts):
        super().__init__(owner)
        self.setWindowTitle("采集设置")
        self.resize(590, 385)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.setVerticalSpacing(12)
        self.fps = choices("30", "15")
        self.fps.setCurrentText(str(opts.fps))
        self.serial = QLineEdit(opts.serial or "")
        self.serial.setPlaceholderText("自动选择 D435i")
        self.source = choices("UR 实时反馈（只读）", "仅相机", "手动输入固定 TCP")
        self.ip = QLineEdit(opts.robot_ip or "")
        self.ip.setPlaceholderText(f"使用标定配置或 {rec.DEFAULT_IP}")
        self.pose = QLineEdit(" ".join(map(str, opts.tcp_pose or [])))
        self.pose.setPlaceholderText("x y z rx ry rz    单位 m、rad")
        self.hand = QLineEdit(str(opts.handeye or ""))
        self.hand.setPlaceholderText("按相机序列号自动加载 T_tcp_cam.txt")
        self.skip = QCheckBox("不使用手眼标定")
        self.skip.setChecked(opts.no_handeye)
        self.folder = QLineEdit(str(opts.output))
        form.addRow("帧率 / FPS", self.fps)
        form.addRow("相机序列号", self.serial)
        form.addRow("机械臂数据", self.source)
        form.addRow("UR 地址", self.ip)
        form.addRow("固定 TCP", self.pose)
        form.addRow("手眼矩阵", row(self.hand, button("选择", self.pick_hand)))
        form.addRow("", self.skip)
        form.addRow("录制根目录", row(self.folder, button("选择", self.pick_folder)))
        layout.addLayout(form)
        layout.addWidget(
            label(
                "原拟合脚本需要实时 UR 数据和手眼矩阵。仅相机、固定 TCP 或跳过标定时，只能采集，不能用于本页的基坐标系拟合。",
                "note",
                True,
            )
        )
        actions = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        actions.button(QDialogButtonBox.Ok).setText("应用")
        actions.button(QDialogButtonBox.Cancel).setText("取消")
        actions.accepted.connect(self.accept)
        actions.rejected.connect(self.reject)
        layout.addWidget(actions)
        self.source.currentIndexChanged.connect(self.sync)
        self.source.setCurrentIndex(1 if opts.camera_only else 2 if opts.tcp_pose is not None else 0)
        self.sync()

    def sync(self):
        self.pose.setEnabled(self.source.currentIndex() == 2)
        self.ip.setEnabled(self.source.currentIndex() == 0)

    def pick_hand(self):
        path, _ = QFileDialog.getOpenFileName(self, "手眼矩阵", str(rec.HANDEYE_DIR), "文本矩阵 (*.txt)")
        if path:
            self.hand.setText(path)
            self.skip.setChecked(False)

    def pick_folder(self):
        path = QFileDialog.getExistingDirectory(self, "录制根目录", self.folder.text())
        if path:
            self.folder.setText(path)

    def accept(self):
        i = self.source.currentIndex()
        try:
            pose = list(map(float, self.pose.text().replace(",", " ").split())) if i == 2 else None
            if pose is not None and (len(pose) != 6 or not all(map(math.isfinite, pose))):
                raise ValueError("固定 TCP 需要 6 个有限数值。")
            hand = self.hand.text().strip()
            if not self.skip.isChecked() and hand and not Path(hand).is_file():
                raise ValueError("找不到指定的手眼矩阵。")
            dest = self.folder.text().strip()
            if not dest or Path(dest).is_file():
                raise ValueError("请选择有效的录制根目录。")
            self.opts = argparse.Namespace(
                fps=int(self.fps.currentText()),
                serial=self.serial.text().strip() or None,
                camera_only=i == 1,
                tcp_pose=pose,
                robot_ip=self.ip.text().strip() or None,
                no_handeye=self.skip.isChecked(),
                handeye=Path(hand) if hand and not self.skip.isChecked() else None,
                output=Path(dest).resolve(),
            )
        except ValueError as exc:
            QMessageBox.warning(self, "请检查采集设置", str(exc))
            return
        super().accept()


def read_take(path, direction):
    meta, frames, _, _, _ = read_capture(path, direction)
    return meta, frames


class HandleMotionPanel(QWidget):
    activity = Signal()
    model_ready = Signal(str)
    inputs_changed = Signal()
    log_signal = Signal(str)

    def __init__(self, preview_only=False):
        super().__init__()
        self.locked = preview_only
        self.setStyleSheet(STYLE)
        self.opts = argparse.Namespace(
            fps=30,
            serial=None,
            robot_ip=None,
            camera_only=False,
            tcp_pose=None,
            handeye=None,
            no_handeye=False,
            output=rec.DEFAULT_OUTPUT,
        )
        self.worker = self.proc = self.packet = self.result_path = None
        self.inhibit_reason = ""
        self.allow_fit = True
        self.auto_read = self.read_attempted = False
        self.stale_image = False
        self.mode, self.state = 0, "idle"
        self.ip = self.last_saved = None
        self.takes = [None, None]
        self.fresh = set()
        self.result_mode = False
        self.out_root = ROOT / "handle_motion_results"

        main = self
        main.setObjectName("base")
        layout = QVBoxLayout(main)
        layout.setSpacing(6)
        layout.setContentsMargins(6, 6, 6, 4)
        self.tabs = QButtonGroup(self)
        tabs = []
        for i, name in enumerate(("01   运动采集", "02   三维拟合")):
            tab = button(name)
            tab.setCheckable(True)
            tab.setMinimumWidth(120)
            self.tabs.addButton(tab, i)
            tabs.append(tab)
        tabs[0].setChecked(True)
        tabs[1].setEnabled(not self.locked)
        self.tabs.idClicked.connect(self.change_tab)
        self.badge = label("仅预览 · 已锁定写入" if self.locked else "相机未开启", "tag")
        layout.addLayout(
            row(
                label("D435i   /   UR5e", "muted"),
                None,
                *tabs,
                None,
                self.badge,
            )
        )
        body = QHBoxLayout()
        body.setSpacing(12)
        layout.addLayout(body, 1)
        left, box = panel()
        body.addWidget(left, 1)
        self.view = View()
        self.view.changed.connect(self.refresh_roi)
        self.view_title = label("实时画面", "section")
        self.channel = capture_choices("RGB 彩色", "深度伪彩色")
        self.channel.currentIndexChanged.connect(self.repaint_frame)
        self.draw = QCheckBox("显示选区")
        self.draw.setChecked(True)
        self.draw.toggled.connect(self.refresh_roi)
        self.detection = label("640 × 480", "muted")
        self.detection.setMinimumWidth(0)
        self.detection.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        toolbar = row(self.view_title, self.detection, self.draw, self.channel)
        toolbar.setStretch(1, 1)
        box.addLayout(toolbar)
        box.addWidget(self.view, 1)
        self.scrub = QWidget()
        sr = QHBoxLayout(self.scrub)
        sr.setContentsMargins(0, 0, 0, 0)
        self.shot = choices(*LABELS)
        self.scrubber = QSlider(Qt.Horizontal)
        self.index = label("帧  —", "muted")
        self.shot.currentIndexChanged.connect(self.set_shot)
        self.scrubber.valueChanged.connect(self.repaint_frame)
        sr.addWidget(self.shot)
        sr.addWidget(self.scrubber, 1)
        sr.addWidget(self.index)
        self.scrub.hide()
        box.addWidget(self.scrub)
        self.coords = label("", "muted")
        self.reset = button("重置选区", self.restore)
        self.full = button("全画面", self.all_pixels)
        box.addLayout(row(self.coords, None, self.full, self.reset))
        self.help = label(
            "左键拖框覆盖 A、B 及中间行程，右键在固定铰轴附近设置黄色参考点。选区只用于拟合。",
            "muted",
            True,
        )
        box.addWidget(self.help)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(360)
        self.pages = QStackedWidget()
        scroll.setWidget(self.pages)
        body.addWidget(scroll)
        self.make_capture()
        self.make_fit()
        self.status = label("开启相机后可检查彩色和深度画面。预览不写入采集目录。", "muted", True)
        self.status.setMinimumHeight(20)
        layout.addWidget(self.status)
        self.refresh_roi()
        self.set_state("idle")
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(33)

    def page(self):
        pg = QWidget()
        pg.setObjectName("base")
        layout = QVBoxLayout(pg)
        layout.setContentsMargins(0, 0, 4, 0)
        layout.setSpacing(6)
        self.pages.addWidget(pg)
        return layout

    def make_capture(self):
        layout = self.page()
        card, box = panel()
        layout.addWidget(card)
        self.settings = button("设置", self.edit_options)
        box.addLayout(row(label("设备连接", "section"), None, self.settings))
        self.camera_info = label("", "muted", True)
        self.hand_info = label("手眼标定   ·   等待相机序列号", "muted", True)
        self.live_info = label("", "muted", True)
        for w in (self.camera_info, self.hand_info, self.live_info):
            box.addWidget(w)
        self.power = button("开启相机预览", self.toggle_camera, "primary")
        self.connect_ur = button("连接 UR（只读）", self.connect_robot)
        box.addWidget(self.power)
        box.addWidget(self.connect_ur)
        card, box = panel()
        layout.addWidget(card)
        self.dir = capture_choices("A → B   竖直到倾斜", "B → A   倾斜到竖直")
        box.addLayout(row(label("录制方向", "section"), None, self.dir))
        self.stats = label("00:00    ·    0 帧", "section")
        box.addWidget(self.stats)
        self.record = button("开始录制", self.toggle_record, "record")
        box.addWidget(self.record)
        self.marks = [button("标记 A"), button("中间 M"), button("标记 B")]
        for btn, text in zip(self.marks, ["A", "intermediate", "B"]):
            btn.clicked.connect(lambda checked=False, value=text: self.mark(value))
        box.addLayout(row(*self.marks))
        self.mark_info = label("每组保存 7 个文件。标记写入 Timestamps.csv，不改变方向。", "muted", True)
        box.addWidget(self.mark_info)
        self.tip = label("", "note", True)
        box.addWidget(self.tip)
        self.open_rec = button("打开最近录制目录", lambda: open_path(self.last_saved))
        self.open_rec.hide()
        box.addWidget(self.open_rec)
        layout.addStretch()

    def make_fit(self):
        layout = self.page()
        card, box = panel()
        layout.addWidget(card)
        box.addWidget(label("选择双向记录", "section"))
        self.pick = []
        self.details = []
        for i, name in enumerate(LABELS):
            b = button(name + "    选择采集目录")
            b.clicked.connect(lambda checked=False, k=i: self.select_take(k))
            self.pick.append(b)
            info = label("待选择", "muted", True)
            self.details.append(info)
            box.addWidget(b)
            box.addWidget(info)
        box.addWidget(
            label(
                "支持新版 NPZ 和旧版 PNG 目录。保持支架和视角一致，拖动滑块检查首尾画面。", "note", True
            )
        )
        card, box = panel()
        layout.addWidget(card)
        box.addWidget(label("拟合参数", "section"))
        form = QFormLayout()
        self.sat = spin(0, 255, 150)
        self.patch = spin(30, W * H, 600)
        self.sat.valueChanged.connect(self.repaint_frame)
        self.patch.valueChanged.connect(self.repaint_frame)
        form.addRow("饱和度下限", self.sat)
        form.addRow("近端像素数", self.patch)
        box.addLayout(form)
        self.strict = QCheckBox("严格检查运动覆盖率")
        box.addWidget(self.strict)
        self.out = button("更改输出根目录", self.choose_out)
        self.out.setToolTip(str(self.out_root))
        self.run_fit = button("拟合并保存到新目录", self.fit, "primary")
        box.addWidget(self.out)
        box.addWidget(self.run_fit)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(82)
        self.log.setMaximumHeight(145)
        self.log.setPlaceholderText("每次拟合单独保存，不覆盖之前的结果。")
        box.addWidget(self.log)
        self.results = QWidget()
        actions = QVBoxLayout(self.results)
        actions.setContentsMargins(0, 0, 0, 0)
        self.fig = choices(
            "回到采集帧", "拟合总览", "轨迹跟踪", "运动分段", "空间采样", "交叉验证", "敏感性"
        )
        self.fig.currentIndexChanged.connect(self.show_result)
        actions.addWidget(self.fig)
        actions.addLayout(
            row(
                button("结果文件夹", lambda: open_path(self.result_path)),
                button("交互 3D", lambda: open_path(self.result_path / "trajectory_3d.html")),
            )
        )
        self.results.hide()
        box.addWidget(self.results)
        layout.addStretch()
        self.fit_controls = [*self.pick, self.sat, self.patch, self.strict, self.out]
        self.run_fit.setEnabled(False)

    def edit_options(self):
        dialog = Settings(self, self.opts)
        if dialog.exec():
            self.opts = dialog.opts
            self.set_state("idle")
            self.status.setText(f"采集根目录   {self.opts.output}")

    @property
    def previewing(self):
        return self.state in ("preview", "ready") and not self.proc

    def sync_control(self, reason, allow_fit, auto_read):
        """Called by the workstation on control changes and on its regular status timer."""
        self.inhibit_reason, self.allow_fit, self.auto_read = reason, allow_fit, auto_read
        if self.worker:
            self.worker.gate.inhibit(reason)
        self.settings.setEnabled(not self.locked and self.state == "idle" and allow_fit)
        if not allow_fit and self.mode and not self.proc:
            self.tabs.button(0).setChecked(True)
            self.change_tab(0)
        self.tabs.button(1).setEnabled(not self.locked and allow_fit and
                                       (self.state == "idle" or self.previewing))
        self.refresh_capture()

    def refresh_capture(self):
        if self.locked or not self.worker or not self.previewing:
            return
        ready = self.state == "ready"
        reason = self.worker.gate.reason()
        if self.stale_image:
            reason = "画面已过期，请等待相机恢复"
        self.connect_ur.setEnabled(not ready and bool(self.ip) and not self.inhibit_reason)
        self.record.setEnabled(ready and not reason)
        if not ready and not self.inhibit_reason and not self.stale_image:
            reason = "请连接 UR（只读）" if self.ip else "请核实标定与设置"
        if reason:
            self.badge.setText("仅预览")
            self.tip.setText(reason)
        else:
            self.badge.setText("已停稳" if self.ip else "未监测 UR")
            self.tip.setText(("请现场确认静止。" if not self.ip else "") + self.normal_tip)

    def set_state(self, state):
        self.state = state
        idle, rec_on = state == "idle", state == "recording"
        can_close = state in ("preview", "ready")
        self.power.setText("开启相机预览" if idle else "关闭相机")
        self.power.setEnabled(idle or can_close)
        self.settings.setEnabled(idle and not self.locked)
        self.connect_ur.setEnabled(state == "preview" and bool(self.ip) and not self.locked)
        self.connect_ur.setText(
            "正在连接…"
            if state == "connecting"
            else (
                "UR 已连接 · 只读"
                if self.ip and state in ("ready", "arming", "recording", "saving")
                else "连接 UR（只读）"
            )
        )
        self.record.setText("停止并保存" if rec_on else "开始录制")
        self.record.setEnabled(not self.locked and rec_on)
        self.dir.setEnabled(idle or can_close)
        for b in self.marks:
            b.setEnabled(rec_on)
        self.tabs.button(1).setEnabled(not self.locked and self.allow_fit and (idle or can_close))
        self.badge.setText(
            "仅预览 · 已锁定写入"
            if self.locked
            else {
                "idle": "相机未开启",
                "starting": "正在启动",
                "preview": "相机预览",
                "connecting": "连接 UR 中",
                "ready": "采集就绪",
                "arming": "准备录制",
                "recording": "●  录制中",
                "saving": "正在保存",
                "closing": "关闭中",
            }[state]
        )
        self.badge.setObjectName("rec" if rec_on else "tag")
        self.badge.style().unpolish(self.badge)
        self.badge.style().polish(self.badge)
        if idle:
            self.camera_info.setText(f"640 × 480   /   {self.opts.fps} FPS   /   RGB + Z16")
            self.live_info.setText(
                "UR   ·   未连接"
                if self.locked
                else (
                    "仅相机"
                    if self.opts.camera_only
                    else (
                        "固定 TCP"
                        if self.opts.tcp_pose
                        else f"UR   ·   {self.opts.robot_ip or '自动读取 IP'}   ·   未连接"
                    )
                )
            )
            self.hand_info.setText(
                "手眼标定   ·   " + ("已禁用" if self.opts.no_handeye else "等待相机序列号")
            )
        self.normal_tip = (
            "仅预览模式。UR 连接、采集及拟合均已禁用。"
            if self.locked
            else (
                "此配置可录制，但不满足本页的基坐标系拟合条件。"
                if self.opts.no_handeye or self.opts.camera_only or self.opts.tcp_pose
                else "保持相机与支架静止。起点和终点各停留 2–3 秒，期间平稳拨动手柄。"
            )
        )
        self.tip.setText(self.normal_tip)
        self.refresh_capture()
        self.activity.emit()

    def toggle_camera(self):
        if not self.power.isEnabled():
            return
        if self.worker is not None:
            self.set_state("closing")
            self.worker.quit_requested.set()
            return
        self.packet = self.ip = None
        self.read_attempted = self.stale_image = False
        self.fresh.clear()
        self.stats.setText("00:00    ·    0 帧")
        self.set_state("starting")
        self.view.placeholder = "正在启动 RealSense…"
        self.view.display(None)
        self.status.setText("等待第一组对齐的彩色与深度图像…")
        self.worker = Camera(self.opts, self.locked)
        self.worker.gate.inhibit(self.inhibit_reason)
        self.worker.event.connect(self.handle_event)
        self.worker.finished.connect(self.camera_closed)
        self.worker.start()
        self.activity.emit()

    def connect_robot(self):
        if not self.locked and self.ip and self.state == "preview" and not self.inhibit_reason:
            self.read_attempted = True
            self.set_state("connecting")
            self.worker.commands.put(("connect", None))

    def toggle_record(self):
        if self.locked or not self.worker:
            return
        if self.state == "recording":
            self.set_state("saving")
            self.status.setText("正在封装无损数据、匹配 UR 时间戳并检查帧数，请等待保存完成。")
            self.worker.commands.put(("stop", None))
        elif self.state == "ready" and self.record.isEnabled():
            worker = self.worker
            if worker.gate.reason():
                return
            i = self.dir.currentIndex()
            text = f"方向   {LABELS[i]}\n录制目录   {self.opts.output}\n\n每组保存 7 个文件。两段预览视频、两份无损 RGB-D 原始数据、相机参数、UR 数据和时间戳。"
            text += "\n\n请确认遥操作已停止、机械臂与相机静止，现场允许手动拨动。"
            if not self.ip:
                text += "\n当前没有实时 UR 反馈，无法自动核实停稳。"
            if self.opts.no_handeye or self.opts.camera_only or self.opts.tcp_pose:
                text += "\n当前设置无法进行本页的基坐标系拟合。"
            if (
                QMessageBox.question(self, "确认开始录制", text, defaultButton=QMessageBox.No)
                == QMessageBox.Yes
                and self.state == "ready" and self.worker is worker
                and self.record.isEnabled() and not worker.gate.reason()
            ):
                self.set_state("arming")
                self.worker.commands.put(("start", DIRECTIONS[i]))

    def mark(self, value):
        if not self.locked and self.state == "recording":
            self.worker.commands.put(("mark", value))

    def handle_event(self, name, arg):
        if name in ("camera", "connected", "recording", "saved", "error", "connect_failed"):
            msg = {
                "camera": "预览已开启",
                "connected": "已连接只读 UR",
                "recording": "开始录制",
                "saved": "已保存",
                "error": "采集异常",
                "connect_failed": "只读连接失败",
            }[name]
            detail = arg[0] if name == "saved" else "" if name == "camera" else arg
            self.log_signal.emit(f"[视觉] {msg} {detail}")
        if name == "camera":
            cam, mount, self.ip, error = arg
            self.camera_info.setText(
                f"{cam['name']}   ·   {cam['serial']}\n640 × 480   /   {cam['color_fps']} FPS   /   RGB + Z16"
            )
            hand = mount.get("handeye_path")
            self.hand_info.setText(
                "标定加载失败"
                if error
                else (
                    (
                        "手眼   ·   "
                        + Path(hand).parent.name
                        + ("   已匹配" if mount.get("serial_verified") else "   序列号未核实")
                    )
                    if hand
                    else "手眼标定   ·   未使用"
                )
            )
            self.hand_info.setToolTip(error or hand or "")
            if self.ip:
                self.live_info.setText(f"UR   ·   {self.ip}   ·   未连接")
            self.set_state("preview" if self.ip or error else "ready")
            self.status.setText(
                error
                or (
                    "相机已开启，预览不写盘。"
                    if self.locked or not self.ip or self.inhibit_reason or self.auto_read
                    else "相机预览中。要记录关节角、TCP 和时间戳，请连接 UR（只读）。"
                )
            )
        elif name == "connected":
            self.set_state("ready")
            self.live_info.setText(f"UR   ·   {arg}   ·   RTDE 50 Hz")
            self.status.setText("已连接 UR 接收端。确认相机安装和当前 TCP 与标定一致。")
        elif name == "connect_failed":
            self.set_state("preview")
            self.status.setText("UR 连接失败，可继续预览。" + arg)
        elif name == "denied":
            self.set_state("ready")
            self.status.setText("未开始录制，" + arg)
        elif name == "interrupting":
            self.set_state("saving")
            self.status.setText("录制中断，正在封存数据。原因：" + arg)
        elif name == "interrupted":
            self.set_state("ready")
            msg = f"录制中断，{arg[1]}。已标记为不完整，请重录。{arg[0]}"
            self.status.setText(msg)
            self.log_signal.emit("[视觉] " + msg)
        elif name == "recording":
            self.mark_info.setText("可标记起点、中间帧和终点。")
            self.set_state("recording")
            self.status.setText(f"正在录制   {arg}")
        elif name == "mark":
            self.mark_info.setText(f"已标记第 {arg[0]} 帧   ·   {arg[1]}")
        elif name == "saved":
            path, meta = arg
            self.inputs_changed.emit()
            i = DIRECTIONS.index(meta["direction"])
            self.last_saved = path
            self.open_rec.show()
            self.set_state("ready")
            self.stats.setText(f"已保存   {meta['frame_count']} 帧")
            robot = meta["robot"]
            msg = f"已保存 {path.name}  ·  7 个文件  ·  {meta['frame_count']} 帧"
            if robot["enabled"]:
                msg += f"  ·  UR 匹配 {robot['matched_frames']} 帧"
            self.dir.setCurrentIndex(1 - i)
            # Never pair a new take with an old selection implicitly.
            if len(self.fresh) == 2 or (1 - i) not in self.fresh:
                self.clear_pair()
            self.takes[i] = None
            self.details[i].setText("待选择")
            self.fresh.discard(i)
            try:
                self.load_take(i, path)
                self.fresh.add(i)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                msg += "  ·  无法用于拟合  " + str(exc)
            self.status.setText(msg)
        elif name == "error":
            self.status.setText(f"采集已停止    {arg}")

    def camera_closed(self):
        if self.state == "closing":
            self.status.setText("相机已关闭。")
        self.worker.deleteLater()
        self.worker = self.packet = self.ip = None
        self.set_state("idle")
        if not self.mode:
            self.view.placeholder = "等待开启相机"
            self.view.display(None)
            self.detection.setText("640 × 480")

    def tick(self):
        if not self.worker or self.mode:
            return
        pkt = self.worker.latest
        stale = pkt is not None and time.monotonic_ns() - pkt[0].host_monotonic_ns > 500_000_000
        if stale and not self.stale_image:
            self.view.placeholder = "画面中断，等待新帧"
            self.view.display(None)
        self.stale_image = stale
        self.refresh_capture()
        if self.auto_read and not self.read_attempted and not stale:
            self.connect_robot()
        if stale:
            return
        if pkt is None or pkt is self.packet:
            return
        self.packet = pkt
        _, _, _, count, elapsed = pkt
        if count and self.state == "recording":
            self.stats.setText(f"{int(elapsed)//60:02d}:{int(elapsed)%60:02d}    ·    {count} 帧")
        self.repaint_frame()

    def restore(self):
        self.view.roi, self.view.seed = DEFAULT_ROI, DEFAULT_SEED
        self.refresh_roi()

    def all_pixels(self):
        self.view.roi = (0, 0, W, H)
        self.refresh_roi()

    def refresh_roi(self):
        self.coords.setText(
            f"ROI   {', '.join(map(str,self.view.roi))}     ·     参考点   {self.view.seed}"
        )
        self.view.overlay = self.draw.isChecked() and not self.result_mode
        self.view.update()
        self.repaint_frame()

    def repaint_frame(self):
        if self.result_mode:
            return
        rate = ""
        if self.mode:
            take = self.takes[self.shot.currentIndex()]
            if not take:
                self.view.display(None)
                self.detection.setText("请选择采集目录")
                self.index.setText("帧  —")
                return
            path, meta, frames = take
            i = min(self.scrubber.value(), len(frames) - 1)
            self.index.setText(f"帧 {i+1} / {len(frames)}")

            try:
                with FrameReader(path, meta, frames) as reader:
                    rgb = reader.read(i)
                    depth = reader.read(i, depth=True) if self.channel.currentIndex() else None
                lut = rec.depth_preview_levels(meta["camera"]["depth_scale_m_per_unit"])
                if (
                    rgb is None
                    or rgb.shape != (H, W, 3)
                    or (
                        self.channel.currentIndex()
                        and (depth is None or depth.shape != (H, W) or depth.dtype != np.uint16)
                    )
                ):
                    raise ValueError("请选择原始 640 × 480 RGB-D 采集目录。")
            except (ValueError, KeyError, OSError, cv2.error) as exc:
                self.status.setText(str(exc))
                self.view.display(None)
                return
        elif self.packet is not None and not self.stale_image:
            frame, lut, fps, _, _ = self.packet
            rgb, depth = frame.color_bgr, frame.depth_z16
            rate = f"{fps:.1f} FPS   ·   " if fps else ""
        else:
            return
        if self.channel.currentIndex():
            display = cv2.applyColorMap(lut[depth], cv2.COLORMAP_TURBO)
            display[depth == 0] = 0
            info = "160–500 mm  ·  无效为黑色"
        elif self.view.overlay:
            det, _ = detect_red_handle(
                rgb, roi=self.view.roi, min_area=700, min_aspect=1.0, saturation_min=self.sat.value()
            )
            display = rgb.copy()
            info = "选区内未检出手柄"
            if det:
                x, y, w, h = cv2.boundingRect(det.contour)
                rx, ry, rw, rh = self.view.roi
                warning = ""
                if min(x, y, W - x - w, H - y - h) <= 3:
                    warning = "手柄贴画面边缘，请检查视野"
                elif min(x - rx, y - ry, rx + rw - x - w, ry + rh - y - h) <= 3:
                    warning = "手柄贴选区边缘，请扩大选区"
                elif cv2.countNonZero(det.target_mask) < self.patch.value():
                    warning = "近端像素不足"
                elif depth is not None and not np.any(depth[det.target_mask != 0]):
                    warning = "手柄区域没有有效深度"
                color = (0, 170, 255) if warning else (230, 255, 255)
                cv2.drawContours(display, [det.contour], -1, color, 2 if warning else 1, cv2.LINE_AA)
                info = warning or f"红色区域 {det.area_px:.0f} px²"
        else:
            display, info = rgb, "640 × 480"
        self.detection.setText(rate + info)
        self.view.display(display)

    def change_tab(self, i):
        if i == self.mode or (i and not self.allow_fit):
            return
        self.mode = i
        self.pages.setCurrentIndex(i)
        self.view.display(None)
        self.scrub.setVisible(bool(i))
        self.view_title.setText("采集帧检查" if i else "实时画面")
        self.view.placeholder = "选择一组采集记录" if i else "等待开启相机"
        self.view.hint = "从右侧分别指定两个方向的目录" if i else "预览不会录制或连接机械臂"
        self.fig.setCurrentIndex(0)
        self.result_mode = False
        if i:
            self.set_shot()
            self.status.setText(
                "选区和参考点对两段数据共同生效。参考点只用于筛选近端红色像素，不是拟合圆心。"
            )
        else:
            self.detection.setText("640 × 480")
            self.status.setText("当前显示实时相机画面。" if self.worker else "预览不写盘。")
        self.refresh_roi()

    def clear_pair(self):
        self.takes = [None, None]
        self.fresh.clear()
        self.results.hide()
        self.log.clear()
        for w in self.details:
            w.setText("待选择")
            w.setToolTip("")
        self.run_fit.setEnabled(False)

    def select_take(self, i):
        if self.locked:
            return
        directory = QFileDialog.getExistingDirectory(
            self, f"选择 {LABELS[i]} 采集目录", str(self.opts.output)
        )
        if directory:
            try:
                self.load_take(i, Path(directory))
                self.inputs_changed.emit()
                self.fresh.clear()
            except (OSError, ValueError, KeyError, TypeError) as exc:
                QMessageBox.warning(self, "采集记录不可用", str(exc))

    def load_take(self, i, path):
        meta, frames = read_take(path, DIRECTIONS[i])
        self.fig.setCurrentIndex(0)
        self.results.hide()
        self.log.clear()
        self.takes[i] = (path, meta, frames)
        fmt = "无损 NPZ" if meta.get("format_version") == 3 else "旧版 PNG"
        if meta.get("color_encoding"):
            fmt = "RGB 差分无损 NPZ"
        self.details[i].setText(
            f"{path.name}\n{fmt}   ·   {len(frames)} 帧   ·   UR 匹配 {meta['robot']['matched_frames']} 帧"
        )
        self.details[i].setToolTip(str(path))
        self.run_fit.setEnabled(all(self.takes) and not self.locked)
        self.shot.setCurrentIndex(i)
        self.set_shot()

    def set_shot(self):
        if not self.mode:
            return
        item = self.takes[self.shot.currentIndex()]
        self.scrubber.setRange(0, len(item[2]) - 1 if item else 0)
        self.scrubber.setValue(0)
        self.repaint_frame()

    def choose_out(self):
        folder = QFileDialog.getExistingDirectory(self, "选择拟合输出根目录", str(self.out_root))
        if folder:
            self.out_root = Path(folder)
            self.out.setToolTip(folder)
            self.status.setText("拟合结果将保存至新子目录    " + folder)

    def fit(self):
        if self.locked or not self.allow_fit or self.proc or not self.mode or not all(self.takes):
            return
        try:
            paths = [item[0] for item in self.takes]
            a, b = [read_take(path, direction)[0] for path, direction in zip(paths, DIRECTIONS)]
            if a["camera"]["serial"] != b["camera"]["serial"] or not np.allclose(
                a["mounting"]["T_tcp_cam"], b["mounting"]["T_tcp_cam"]
            ):
                raise ValueError("相机或手眼标定不一致，请重新选择数据。")
            if not FIT.is_file():
                raise ValueError(f"未找到拟合程序 {FIT}")
            poses = [np.array(m["mounting"]["reference_T_base_tcp"]) for m in (a, b)]
            delta = np.linalg.norm(poses[0][:3, 3] - poses[1][:3, 3]) * 1000
            angle = np.degrees(
                np.arccos(np.clip((np.trace(poses[0][:3, :3].T @ poses[1][:3, :3]) - 1) / 2, -1, 1))
            )
        except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
            QMessageBox.warning(self, "数据检查", str(exc))
            return
        self.output = self.out_root / datetime.now().strftime("fit_%Y%m%d_%H%M%S_%f")
        desc = (
            f"A → B    {paths[0].name}\nB → A    {paths[1].name}\n"
            f"两段参考 TCP 相差 {delta:.2f} mm、{angle:.2f}°\n"
            f"ROI {self.view.roi}    参考点 {self.view.seed}\n\n"
            f"请确认两次录制的支架摆放、工具与 TCP 设置一致，选区适用。\n保存到新目录\n{self.output}"
        )
        if (
            QMessageBox.question(self, "确认拟合并保存", desc, defaultButton=QMessageBox.No)
            != QMessageBox.Yes
            or not self.allow_fit or not self.mode
        ):
            return
        if self.output.exists():
            QMessageBox.warning(self, "输出目录冲突", "目标已存在，请重新启动拟合。")
            return
        self.fig.setCurrentIndex(0)
        self.results.hide()
        self.log.setPlainText("正在读取原始 RGB-D 帧…")
        self.inputs_changed.emit()
        self.log_signal.emit("[拟合] 正在检查双向数据。")
        self.busy(True)
        self.status.setText("正在拟合与交叉验证，请等待完成。")
        args = [
            "-B",
            "-u",
            str(FIT),
            "--a-to-b",
            str(paths[0]),
            "--b-to-a",
            str(paths[1]),
            "--out",
            str(self.output),
            "--roi",
            *map(str, self.view.roi),
            "--seed",
            *map(str, self.view.seed),
            "--patch",
            str(self.patch.value()),
            "--saturation-min",
            str(self.sat.value()),
        ]
        if self.strict.isChecked():
            args.append("--strict-coverage")
        self.proc = QProcess(self)
        self.activity.emit()
        self.proc.setWorkingDirectory(str(ROOT))
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")
        self.proc.setProcessEnvironment(env)
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self.read_log)
        self.proc.finished.connect(self.finished_fit)
        self.proc.errorOccurred.connect(self.fit_error)
        self.proc.start(sys.executable, args)

    def busy(self, flag):
        for w in [*self.fit_controls, self.run_fit, self.reset, self.full, self.tabs.button(0)]:
            w.setEnabled(not flag)
        self.activity.emit()
        self.view.editable = not flag
        self.run_fit.setText("拟合中…" if flag else "拟合并保存到新目录")

    def read_log(self):
        if self.proc:
            text = bytes(self.proc.readAllStandardOutput()).decode("utf-8", errors="replace").strip()
            if text:
                self.log.appendPlainText(text)

    def fit_error(self, err):
        if err == QProcess.FailedToStart:
            self.log.appendPlainText(self.proc.errorString())
            self.finished_fit(-1, QProcess.CrashExit)

    def finished_fit(self, code, status):
        if self.proc is None:
            return
        self.read_log()
        self.proc.deleteLater()
        self.proc = None
        self.busy(False)
        if code or status != QProcess.NormalExit:
            self.log_signal.emit("[拟合] 未完成，未向任务页传入结果。请检查拟合页日志。")
            self.status.setText("拟合未完成，请查看日志。检查首尾停留、选区、参考点和同步数据。")
            return
        try:
            data = json.loads((self.output / "models.json").read_text(encoding="utf-8"))
            stats = []
            for i, key in enumerate(DIRECTIONS):
                m = data["proximal"][key]
                stats.append(
                    f"{LABELS[i]}    R {m['radius_mm']:.2f} mm    {m['signed_sweep_deg']:.2f}°"
                    f"    RMSE {m['same_direction']['arc_rmse_mm']:.3f} mm"
                )
            if data["sparse_directions"]:
                stats.insert(0, "覆盖稀疏，仅供探索。建议重新采集。")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.status.setText(f"读取结果失败   {exc}")
            return
        self.log.appendPlainText("\n".join(stats))
        self.result_path = self.output
        self.model_ready.emit(str(self.output / "models.json"))
        self.results.show()
        self.fig.setCurrentIndex(1)
        self.status.setText(f"已保存到 {self.output}    结果用于机构分析，不能直接作为控制轨迹。")

    def show_result(self, i):
        self.result_mode = bool(i)
        self.view_title.setText("拟合图表" if i else "采集帧检查" if self.mode else "实时画面")
        self.scrub.setVisible(self.mode == 1 and not i)
        for w in (self.coords, self.draw, self.channel, self.reset, self.full, self.help):
            w.setVisible(not i)
        self.view.overlay = self.draw.isChecked() and not i
        if i:
            name = (
                "",
                "fit_overview",
                "tracking",
                "segmentation",
                "sampling",
                "validation",
                "sensitivity",
            )[i]
            self.view.image = QImage(str(self.result_path / (name + ".png")))
            self.view.update()
            self.detection.setText(self.fig.currentText())
        else:
            self.repaint_frame()

    def keyPressEvent(self, e):
        if not self.mode and not e.isAutoRepeat() and not e.modifiers():
            key = e.key()
            if key in (Qt.Key_Q, Qt.Key_Escape):
                if self.worker and self.power.isEnabled():
                    self.toggle_camera()
                return
            if key in (Qt.Key_1, Qt.Key_2) and self.dir.isEnabled():
                self.dir.setCurrentIndex(int(key == Qt.Key_2))
                return
            if key == Qt.Key_R and self.record.isEnabled():
                self.toggle_record()
                return
            for k, value in ((Qt.Key_A, "A"), (Qt.Key_B, "B"), (Qt.Key_M, "intermediate")):
                if key == k:
                    self.mark(value)
                    return
        super().keyPressEvent(e)
