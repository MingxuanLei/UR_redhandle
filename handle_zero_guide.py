"""Read-only assistance for matching an autonomous trial's zero conditions."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from PySide6.QtWidgets import QGroupBox, QLabel, QPushButton, QFileDialog, QVBoxLayout, QHBoxLayout, QMessageBox
from PySide6.QtCore import Qt

from handle_multisource import optional, compare_value
from handle_dynamic_background import AUTO


def pose_delta(target, actual):
    a, b = np.asarray(target, float), np.asarray(actual, float)
    if any(x.shape != (6,) or not np.isfinite(x).all() for x in (a,b)):
        raise ValueError("清零位姿无效")
    angle = (Rotation.from_rotvec(a[3:]).inv()*Rotation.from_rotvec(b[3:])).magnitude()
    return float(np.linalg.norm(a[:3]-b[:3])*1000), float(np.rad2deg(angle))


def read_reference(file):
    p = Path(file)
    if p.name != "trial.npz" or not p.is_file():
        raise ValueError("请选择自主任务记录 trial.npz")
    m = json.loads(p.with_suffix(".json").read_text("utf-8-sig"))
    if (m.get("mode") != AUTO or m.get("failed") or
            m.get("completed", "任务回放完成" in m.get("result","")) is not True):
        raise ValueError("请选择已完成的自主任务日志")
    zero = m.get("ft_zero") or {}
    if not zero.get("success"):
        raise ValueError("该日志没有成功清零的位姿记录")
    target = zero["before"]["tcp"]
    pose_delta(target, target)
    speeds = [float(m["playback"][k+"_percent"]) for k in ("grasp","rotation","retreat")]
    if (not np.isfinite(speeds).all() or m["direction"] not in ("A_to_B","B_to_A")
            or len(m["sha256"]) != 64):
        raise ValueError("参考任务信息不完整")
    with np.load(p,allow_pickle=False) as src:
        if len(src["robot_s"]) != m.get("samples", len(src["robot_s"])) or not np.any(src["phase"] == 2):
            raise ValueError("参考日志缺少旋转段或帧数不符")
    gap = m.get("initial_opening")
    return dict(source=str(p.resolve()), direction=m["direction"], sha256=m["sha256"],
                ip=m.get("ip"), pose=target, speeds=speeds, payload=m.get("payload") or {},
                offset=m.get("tcp_offset_m_rad"), gap=gap if gap is not None and 0<=gap<=1 else None)


def display_pose(pose, gap):
    g = "—" if gap is None else f"{gap:.4f}"
    if pose is None:
        return "等待有效反馈    开度 " + g
    xyz = "  ".join(f"{v*1000:.2f}" for v in pose[:3])
    rv = "  ".join(f"{v:.4f}" for v in pose[3:])
    return f"{xyz} mm  /  {rv} rad  ·  开度 {g}"


class ZeroGuide(QGroupBox):
    def __init__(self, trial):
        super().__init__("动态空载 · 清零前对照")
        self.trial = trial
        self.ref = None
        box = QVBoxLayout(self)
        row = QHBoxLayout()
        self.pick = QPushButton("选择清零参考日志…")
        self.pick.clicked.connect(self.choose)
        self.reset = QPushButton("清除")
        self.reset.clicked.connect(self.clear)
        row.addWidget(self.pick,1)
        row.addWidget(self.reset)
        box.addLayout(row)
        self.summary = QLabel()
        self.summary.setTextFormat(Qt.PlainText)
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        box.addWidget(self.summary)

    def clear(self):
        self.ref = None
        self.summary.setToolTip("")
        self.trial.refresh()

    def choose(self):
        dialog = QFileDialog(self,"选择同方向自主任务的参考日志",self.trial.directory.text(),"回放记录 (trial.npz)")
        dialog.setFileMode(QFileDialog.FileMode.ExistingFile)
        dialog.fileSelected.connect(self.load)
        dialog.finished.connect(dialog.deleteLater)
        dialog.open()

    def load(self, file):
        try:
            self.ref = read_reference(file)
        except Exception as exc:
            self.clear()
            QMessageBox.warning(self,"清零参考不可用",str(exc))
            return
        self.summary.setToolTip(self.ref["source"]+"\n参考负载 "+str(self.ref["payload"])+
                                "\n参考 TCP 偏置 "+str(self.ref["offset"]))
        self.trial.refresh()

    def update_live(self, free):
        ref = self.ref
        self.pick.setEnabled(free)
        self.reset.setEnabled(free and ref is not None)
        self.update_values()

    def update_values(self):
        t,ref = self.trial,self.ref
        if not ref or t.plan is None:
            self.summary.setText("选同方向真实操作的 trial.npz，对照清零前位姿。仅提示，不会自动移动。")
            return
        if t.w.worker_running:
            self.summary.setText("操作进行中，暂停清零前对照。")
            return
        ur, s = t.c.ur, t.static
        rx = ur.rtde_r if ur.connected else None
        pose = s.current_tcp if rx is not None else None
        gap = s.current_gap if rx is not None else None
        errors = []
        if t.plan.info["direction"] != ref["direction"]:
            errors.append("方向")
        if t.plan.sha != ref["sha256"]:
            errors.append("任务文件")
        if rx is not None and ur.ip != ref["ip"]:
            errors.append("UR 地址")
        if not t.zero_ft.isChecked():
            errors.append("未选清零")
        speeds = [100,t.speed.value(),t.retreat_speed.value()]
        if speeds != ref["speeds"]:
            errors.append("速度")
        status = "位置差 —   姿态差 —"
        if pose is not None:
            mm,deg = pose_delta(ref["pose"],pose)
            status = f"位置差 {mm:.2f} mm   姿态差 {deg:.3f}°"
            if mm > 5 or deg > 1:
                errors.append("清零位姿")
        if gap is not None and ref["gap"] is not None and abs(gap-ref["gap"]) > .01:
            errors.append("初始开度")
        tools = []
        for key,method,size,name in (("mass_kg","getPayload",0,"质量"),("cog_m","getPayloadCog",3,"重心"),
                                     ("inertia_kg_m2","getPayloadInertia",6,"惯量")):
            tools.append(name+compare_value(ref["payload"].get(key),optional(rx,method,size)))
        title = Path(ref["source"]).parent.name+"  ·  "+ref["direction"].replace("_to_"," → ")
        pct = lambda v: "/".join(f"{x:g}" for x in v)
        self.summary.setText("\n".join([title,"参考  "+display_pose(ref["pose"],ref["gap"]),
            "当前  "+display_pose(pose,gap),status+"   ·   "+s.motion,
            f"抓取/旋转/撤离 (%)   参考 {pct(ref['speeds'])}   当前 {pct(speeds)}",
            "  ".join(tools)+"  ·  TCP 偏置在预检时核对（见日志）",
            ("差异  "+"、".join(errors) if errors else "方向、任务、速度及清零选项一致")+
            "  ·  仅供对照，需人工确认无接触"]))
