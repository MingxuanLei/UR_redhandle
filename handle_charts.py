"""Qt 内嵌图与 PNG 共用相同绘制函数。无 pyplot，无外部窗口。"""

from __future__ import annotations
from contextlib import contextmanager
import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np
from scipy.spatial.transform import Rotation
from handle_axis import MODES

BLUE = "#1864a2"
ORANGE = "#c35b13"
TEAL = "#008578"
RED = "#b13b4a"
COLORS = [BLUE, ORANGE, TEAL, RED, "#7754ac", "#5d6a33"]
VIEWS = {
    "space": "三维轨迹",
    "arm": "机械臂简图",
    "teach": "夹持窗口",
    "q_rad": "关节角",
    "qd_rad_s": "关节速度",
    "qdd_rad_s2": "关节加速度",
    "jerk_rad_s3": "加加速度",
    "pose": "TCP 位姿",
    "errors": "回代误差",
    "condition": "奇异性",
    "models": "模型对比",
}
UNITS = {"q_rad": "rad", "qd_rad_s": "rad/s", "qdd_rad_s2": "rad/s²", "jerk_rad_s3": "rad/s³"}


@contextmanager
def style():
    with mpl.rc_context(
        {
            "font.family": ["Microsoft YaHei", "DejaVu Sans"],
            "font.size": 9,
            "axes.unicode_minus": False,
            "axes.edgecolor": "#bac6d0",
            "axes.labelcolor": "#364d61",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": "#e0e7eb",
            "legend.frameon": False,
            "axes.axisbelow": True,
        }
    ):
        yield


def setup(ax, ylabel, xlabel="时间 (s)"):
    ax.grid(True)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    ax.margins(x=0.015)
    ax.tick_params(labelsize=8)


def teach_plot(fig, inputs):
    data = inputs["teach"]
    t = data["timestamp"]
    a, b = fig.subplots(2, 1, sharex=True)
    a.plot(t, data["gripper_open"], color=BLUE)
    setup(a, "实际开度", "")
    valid = data["sync_valid"]
    xyz = data["actual_tcp_pose"][:, :3]
    ref = inputs["grasp"]["reference_index"]
    distance = np.linalg.norm(xyz - xyz[ref], axis=1) * 1000
    b.plot(t, np.where(valid, distance, np.nan), color=ORANGE)
    setup(b, "距夹持帧 (mm)", "示教时间 (s)")
    for ax in (a, b):
        ax.axvspan(*inputs["grasp"]["window_s"], color=TEAL, alpha=0.16, label="稳定窗口")
        ax.axvline(t[ref], ls="--", lw=1.4, color=TEAL, label=f"参考帧 {ref}")
    a.legend(loc="lower left", ncol=2)
    a.set_title(f"{inputs['grasp']['state']} 位夹持示教 · 实际开度与 TCP 位移", loc="left")


def spatial(fig, result, index, arm):
    out = result["arrays"]
    info = result["report"]["axis"]
    mode = info["selected"]
    model = info["models"][mode]
    ax = fig.add_subplot(111, projection="3d")
    c = np.array(model["center_mm"])
    n = np.array(model["axis"])
    start = np.array(info["feature_radius_unit"]) * model["radius_mm"]
    arc = Rotation.from_rotvec(np.outer(out["theta_rad"], n)).apply(start) + c
    trajectory = out["target_base_tcp_m"][:, :3, 3] * 1000
    actual = out["fk_base_tcp_m"][:, :3, 3] * 1000
    points = out["joint_origins_m"] * 1000
    along = (trajectory[0] - c) @ n
    axis_line = c + np.array([[min(0, along) - 22], [max(0, along) + 22]]) * n
    extent = [trajectory, arc, axis_line]
    if arm:
        extent.append(points.reshape(-1, 3))
    xyz = np.vstack(extent)
    mid = (xyz.max(axis=0) + xyz.min(axis=0)) * 0.5
    delta = np.maximum(np.ptp(xyz, axis=0) * 0.55 + 10, 48)
    for val, radius, setter in zip(mid, delta, (ax.set_xlim, ax.set_ylim, ax.set_zlim)):
        setter(val - radius, val + radius)
    ax.set_box_aspect(delta, zoom=0.96)
    ax.set_proj_type("ortho")
    from matplotlib.ticker import MaxNLocator

    for xyz_axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        xyz_axis.set_major_locator(MaxNLocator(4))
    ax.tick_params(labelsize=7, pad=0)
    ax.set_xlabel("X (mm)", labelpad=1)
    ax.set_ylabel("Y (mm)", labelpad=1)
    ax.set_zlabel("Z (mm)", labelpad=1)
    ax.view_init(24, -55 if arm else -132)
    ax.plot(*axis_line.T, color="#48555e", linestyle="--", label="拟合轴线")
    ax.scatter(*c, color="#48555e", s=15)
    ax.plot(*trajectory.T, color=BLUE, lw=2.7, label="目标 TCP")
    ax.scatter(*actual[:: max(1, len(actual) // 22)].T, color=TEAL, s=12, label="正解回代")
    ax.plot(*arc.T, color=RED, lw=2.1, label="视觉特征圆弧")
    if not arm:
        for key, col, name in [("A_to_B", ORANGE, "正向观测"), ("B_to_A", "#965c9d", "反向观测")]:
            cloud = result["clouds"].get(key + "_" + info["feature"])
            if cloud is not None:
                ax.scatter(*cloud.T, color=col, s=5, alpha=0.45, label=name)
        for pos, txt in zip(trajectory[[0,-1]], result["report"]["direction"].split("_to_")):
            ax.text(
                *(pos + [0, 0, 10]),
                txt,
                color=BLUE,
                weight="bold",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1),
            )
        for k in np.linspace(0, len(trajectory) - 1, 5, dtype=int):
            for j, col in enumerate(("#ca4455", "#238061", "#397ac7")):
                ax.plot(
                    *np.stack((trajectory[k], trajectory[k] + out["target_base_tcp_m"][k, :3, j] * 14)).T,
                    color=col,
                    alpha=0.48,
                )
    (body,) = ax.plot(
        [], [], [], "o-", color="#475a70", ms=4, lw=3, label="名义连杆" if arm else "_hidden"
    )
    (link,) = ax.plot([], [], [], "o:", color=ORANGE, lw=1.6, ms=4, label="TCP 至特征")
    triad = [ax.plot([], [], [], color=col, lw=2)[0] for col in ("#ca4455", "#238061", "#397ac7")]
    ax.legend(loc="upper left", bbox_to_anchor=(-0.25, 1.0), fontsize=8)
    ax.set_title(
        "UR5e 运动学简图 · 不含碰撞体" if arm else "基坐标系 · 轴线及候选轨迹", fontsize=10, pad=0
    )

    def update(i):
        x = actual[i]
        point = out["fk_base_tcp_m"][i, :3, :3] @ np.eye(3) * (60 if arm else 24)
        if arm:
            body.set_data_3d(*points[i].T)
        link.set_data_3d(*np.stack((x, arc[i])).T)
        for j, item in enumerate(triad):
            item.set_data_3d(*np.stack((x, x + point[:, j])).T)

    update(index)
    return update


def draw(fig, key, result, index=0):
    fig.clear()
    if key == "teach":
        teach_plot(fig, result["inputs"])
        return None
    if key in ("space", "arm"):
        return spatial(fig, result, index, key == "arm")
    out = result["arrays"]
    r = result["report"]
    t = out["time_s"]
    if key == "models":
        a, b = fig.subplots(2, 1)
        x = r["axis"]["models"]
        labels = [MODES[k].replace(" · ", " ") for k in x]
        for ax, field, title in [
            (a, "angle_deg", r["direction"].replace("_to_", " → ") + " 转角 (°)"),
            (b, f"tcp_{r['direction'][-1]}_diff_mm", "与当前 TCP 终点差 (mm)"),
        ]:
            rects = ax.bar(
                np.arange(len(x)),
                [z[field] for z in x.values()],
                color=[TEAL if k == r["axis"]["selected"] else BLUE for k in x],
            )
            ax.bar_label(rects, fmt="%.2f", fontsize=8)
            ax.set_xticks(range(len(x)), labels, fontsize=8)
            ax.set_title(title, loc="left")
            ax.margins(y=0.25)
        return None
    if key in UNITS:
        ax = fig.subplots()
        for j, color in enumerate(COLORS):
            ax.plot(t, out[key][:, j], color=color, lw=1.5, label=f"J{j+1}")
        setup(ax, VIEWS[key] + f" ({UNITS[key]})")
        ax.legend(ncol=6, loc="lower left", bbox_to_anchor=(0, 1.0))
        axes = [ax]
    else:
        a, b = fig.subplots(2, 1, sharex=True)
        axes = [a, b]
        if key == "errors":
            a.plot(t, out["position_error_mm"], color=BLUE, label="位置")
            a.plot(t, out["constraint_error_mm"], color=ORANGE, label="圆约束", linestyle="--")
            a.legend(ncol=2)
            b.plot(t, out["orientation_error_deg"], color=TEAL)
            labels = ("位置误差 (mm)", "姿态误差 (°)")
        elif key == "condition":
            a.plot(t, out["sigma_min"], color=BLUE)
            a.axhline(r["limits"]["min_scaled_singular"], color=RED, ls="--", label="筛查阈值")
            a.legend()
            b.plot(t, out["jacobian_condition"], color=TEAL)
            labels = ("最小奇异值", "条件数")
            a.set_title("平移雅可比按 0.4 m 归一化", loc="left")
        else:
            pose = out["target_base_tcp_m"]
            rv = Rotation.from_matrix(pose[:, :3, :3] @ pose[0, :3, :3].T).as_rotvec()
            for j, col in enumerate(COLORS[:3]):
                a.plot(t, pose[:, j, 3] * 1000, color=col, label="XYZ"[j])
                b.plot(t, np.degrees(rv[:, j]), color=col, label="XYZ"[j])
            a.legend(ncol=3)
            labels = ("TCP (mm)", "相对起点旋转向量 (°)")
        setup(a, labels[0], "")
        setup(b, labels[1])
    cursor = [ax.axvline(t[index], color="#778994", lw=1.0, linestyle=":") for ax in axes]

    def update(i):
        for line in cursor:
            line.set_xdata([t[i], t[i]])

    return update


def save_plots(result, folder):
    with style():
        for key in VIEWS:
            fig = Figure(figsize=(9.6, 5.6), dpi=125, layout="constrained")
            FigureCanvasAgg(fig)
            draw(fig, key, result, len(result["arrays"]["time_s"]) // 2)
            fig.savefig(folder / (key + ".png"), bbox_inches="tight", pad_inches=0.16)
            fig.clear()
