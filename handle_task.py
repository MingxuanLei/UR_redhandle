"""固定支架任务的数据检查、夹持参考提取与快照。仅离线文件操作。"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
TASKS = ROOT / "handle_tasks"
DIRECTIONS = ("A_to_B", "B_to_A")
WINDOW_S = 0.5
# 下列是筛除明显运动的初始统计阈值，不代表硬件公差或夹紧力要求。
LIMITS = {
    "max_gap_s": 0.10,
    "joint_span_rad": 0.012,
    "opening_span": 0.025,
    "tcp_span_mm": 2.0,
    "tcp_rotation_deg": 1.0,
    "valid_fraction_min": 0.80,
}


def read_json(path):
    return Path(path).read_text(encoding="utf-8-sig")


def source(path):
    path = Path(path).resolve()
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return {"path": str(path), "sha256": digest}


def vector(x, shape, name):
    v = np.asarray(x, dtype=float)
    if v.shape != shape or not np.isfinite(v).all():
        raise ValueError(f"{name} 数据形状有误或含无效值")
    return v


def model_info(path, fixture=""):
    item = source(path)
    m = json.loads(read_json(path))
    if m["units"] != "mm, degrees, seconds; UR base frame":
        raise ValueError("需要 UR 基坐标系下的毫米制 models.json。")
    report = m["proximal"]
    notes, lines = [], []
    ips = set()
    if not m.get("serial_verified"):
        notes.append("手眼标定的相机序列号未经确认。")
    if m.get("sparse_directions"):
        notes.append("运动采样稀疏，建议重新录制。")
    if "T_tcp_cam_m" in m:
        vector(m["T_tcp_cam_m"], (4, 4), "手眼矩阵")
    for sign, direction in zip((1, -1), DIRECTIONS):
        r = report[direction]
        take = m["takes"][direction]
        if take.get("robot_ip"):
            ips.add(take["robot_ip"])
        vector(r["center_base_mm"], (3,), "圆心")
        axis = vector(r["axis_unit_base"], (3,), "转轴")
        vector(r["endpoint_medians_base_mm"], (2, 3), "端点")
        radius, sweep, same, cross = vector(
            [
                r["radius_mm"],
                r["signed_sweep_deg"],
                r["same_direction"]["arc_rmse_mm"],
                r["opposite_direction"]["arc_rmse_mm"],
            ],
            (4,),
            "弧线参数",
        )
        if (
            not np.isclose(np.linalg.norm(axis), 1.0, atol=0.001)
            or min(same, cross) < 0
            or radius <= 0
            or sweep * sign <= 0
        ):
            raise ValueError(f"{direction} 拟合方向、半径、误差或单位转轴无效")
        lines.append(
            f"{direction.replace('_to_', ' → ')}    半径 {radius:.2f} mm    转角 {sweep:.2f}°"
            f"    同向 / 反向 RMSE {same:.2f} / {cross:.2f} mm    有效帧 {take['valid_frames']}/{take['frames']}"
        )
    agree = report["agreement"]
    center, angle = vector([agree["center_distance_mm"], agree["axis_angle_deg"]], (2,), "双向一致性")
    da, db = vector(agree["endpoint_A_B_distance_mm"], (2,), "端点差")
    lines.append(
        f"圆心差 {center:.2f} mm    轴线夹角 {angle:.2f}°    A / B 端点差 {da:.2f} / {db:.2f} mm"
    )
    if len(ips) > 1:
        raise ValueError("双向记录使用了不同的机器人 IP，请核实数据来源。")
    item.update(
        fixture_id=m.get("fixture_id") or "",
        robot_ip=next(iter(ips), ""),
        summary=lines,
        notes=notes,
        model=m,
    )
    return item


# 两份早期普通示教没有状态字段，按内容识别，改名不改变状态。
KNOWN_STATES = {
    "49d3ad8fbb35c04602744af37cc828e0bd30b73298b2d1184933e0044363330f": "A",
    "066014682bd9f177d91f5b26da4bb0d0bad62d65676985f9ae4e42f702cc25b8": "B",
}


def check_grasp_state(data, sha, state):
    recorded = str(data.get("grasp_state", "")) or KNOWN_STATES.get(sha)
    if recorded and recorded != state:
        raise ValueError(f"示教为 {recorded} 位，请核对方向和示教文件。")


def grasp_info(path, state, fixture="", end=None, *, allow_ordinary=False):
    """取标记之前的 0.5 s。末帧只作为缺标记时的建议，必须由操作者复核。"""
    item = source(path)
    with np.load(path, allow_pickle=False) as data:
        tag = str(data.get("fixture_id", ""))
        kind = str(data.get("record_type", "legacy"))
        check_grasp_state(data, item["sha256"], state)
        imported = allow_ordinary and kind == "ordinary" and "executable" not in data
        if (kind not in (state, "legacy") and not imported) or state not in ("A", "B"):
            raise ValueError(f"该文件类型为 {kind}，不能绑定为 {state} 夹持。")
        if bool(data.get("interrupted", False)):
            raise ValueError("记录中断，不能用作夹持参考。请重新记录并先停止记录，再结束遥操作。")
        t = np.asarray(data["timestamp"], dtype=float)
        if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) < 0):
            raise ValueError("示教时间戳不完整或乱序")
        q = vector(data["ur_q"], (len(t), 6), "关节角")
        g = vector(data["gripper_open"], (len(t),), "夹爪开度")
        if g.min() < 0 or g.max() > 1:
            raise ValueError("开度超出 0–1")
        marker = float(data.get("marker_s", np.nan))
        method = "manual" if end is not None else "marker" if np.isfinite(marker) else "tail"
        if end is None:
            end = marker if method == "marker" else t[-1]
        if not np.isfinite(end) or not t[0] <= end <= t[-1] + 0.0005:
            raise ValueError(f"结束时刻应在 {t[0]:.4f} 到 {t[-1]:.4f} 秒之间。")
        last = int(np.searchsorted(t, end, side="right") - 1)
        first = max(0, int(np.searchsorted(t, t[last] - WINDOW_S, side="right") - 1))
        w = slice(first, last + 1)
        if last - first < 5 or t[last] - t[first] < WINDOW_S - 0.001:
            raise ValueError(f"{state} 标记前不足 {WINDOW_S} 秒或帧数太少，调整结束时刻或重新记录。")
        gap = float(np.diff(t[w]).max())
        span = float(np.ptp(q[w], axis=0).max())
        opening_span = float(np.ptp(g[w]))
        if (
            gap > LIMITS["max_gap_s"]
            or span > LIMITS["joint_span_rad"]
            or opening_span > LIMITS["opening_span"]
        ):
            raise ValueError(
                f"{state} 窗口未通过静止检查。帧间隔 {gap:.3f} s，最大关节极差 {span:.4f} rad，"
                f"开度极差 {opening_span:.4f}。请调整结束时刻或重新夹持。"
            )
        notes = []
        if kind == "legacy":
            notes.append(f"{state} 旧示教，请人工核对起始状态。")
        if method == "tail":
            notes.append(f"{state} 未标记，暂取末段，请确认尚未松开。")
        indices = np.arange(first, last + 1)
        metric = dict(max_gap_s=gap, joint_span_rad=span, opening_span=opening_span)
        offset, tcp, stamp = None, None, None
        if "actual_tcp_pose" in data:
            from scipy.spatial.transform import Rotation

            poses = np.asarray(data["actual_tcp_pose"], dtype=float)
            stamps = np.asarray(data["robot_timestamp_s"], dtype=float)
            synced = np.asarray(data["sync_valid"], dtype=bool)
            if poses.shape != q.shape or synced.shape != t.shape or stamps.shape != t.shape:
                raise ValueError("TCP、同步标志或控制器时间戳维度不正确")
            good = synced[w] & np.isfinite(poses[w]).all(axis=1) & np.isfinite(stamps[w])
            metric["valid_fraction"] = float(good.mean())
            indices = indices[good]
            if metric["valid_fraction"] < LIMITS["valid_fraction_min"] or len(indices) < 5:
                raise ValueError(f"{state} TCP 同步有效率 {good.mean():.1%}，请检查 RTDE 连接。")
            dt = np.diff(stamps[indices])
            if (
                np.any(dt < 0)
                or dt.max() > LIMITS["max_gap_s"]
                or dt.sum() < 0.38
                or len(np.unique(stamps[indices])) < 8
            ):
                raise ValueError(f"{state} 控制器时间戳停滞或跳变")
            p = poses[indices]
            dist = float(np.linalg.norm(np.ptp(p[:, :3], axis=0)) * 1000.0)
            rot = Rotation.from_rotvec(p[:, 3:])
            angle = float(np.degrees((rot[0].inv() * rot).magnitude().max()))
            metric.update(tcp_span_mm=dist, tcp_rotation_deg=angle)
            if dist > LIMITS["tcp_span_mm"] or angle > LIMITS["tcp_rotation_deg"]:
                raise ValueError(f"{state} TCP 仍在移动，位置范围 {dist:.2f} mm、姿态变化 {angle:.2f}°。")
            if str(data.get("tcp_offset_source", "unknown")) != "unknown":
                offset = vector(data["tcp_offset_m_rad"], (6,), "TCP 偏置").tolist()
        elif kind != "legacy":
            raise ValueError("新记录缺少实测 TCP。")
        else:
            notes.append(f"{state} 缺实测 TCP，仅保存关节参考，不用零值补齐。")
        if offset is None:
            notes.append(f"{state} 无 TCP 偏置记录。")
        # 选取靠近中位数的同一实测帧，避免把各关节中位数拼成虚构的位姿。
        deviation = np.linalg.norm(q[indices] - np.median(q[indices], axis=0), axis=1)
        ref = int(indices[np.argmin(deviation)])
        if "actual_tcp_pose" in data:
            tcp, stamp = poses[ref].tolist(), float(stamps[ref])
        item.update(
            state=state,
            fixture_id=tag,
            robot_ip=str(data.get("robot_ip", "")),
            record_type=kind,
            window_s=[float(t[first]), float(t[last])],
            sample_count=last - first + 1,
            method=method,
            marker_s=marker if np.isfinite(marker) else None,
            reference_index=ref,
            reference_s=float(t[ref]),
            robot_timestamp_s=stamp,
            ur_q_rad=q[ref].tolist(),
            gripper_open=float(g[ref]),
            actual_tcp_m_rad=tcp,
            tcp_offset_m_rad=offset,
            quality=metric,
            notes=notes,
        )
        return item


def review(paths, fixture="", ends=None, *, review_sources=True):
    # 兼容早期调用方的 fixture 参数，仅作来源备注。
    ends = {} if ends is None else ends
    if not paths.get("model"):
        raise ValueError("先选择双向拟合的 models.json。")
    model = model_info(paths["model"])
    grasps = {}
    for state in "AB":
        if not paths.get(state):
            continue
        grasps[state] = grasp_info(paths[state], state, end=ends.get(state), allow_ordinary=True)
    if len(grasps) == 2:
        a, b = grasps.values()
        if a["sha256"] == b["sha256"]:
            raise ValueError("A 和 B 不可使用同一份示教。")
        offsets = [x["tcp_offset_m_rad"] for x in (a, b)]
        if all(v is not None for v in offsets) and not np.allclose(*offsets, rtol=0, atol=1e-6):
            raise ValueError("A 与 B 的 TCP 偏置不同。")
    if len({v["robot_ip"] for v in (model, *grasps.values()) if v["robot_ip"]}) > 1:
        raise ValueError("模型和示教的机器人 IP 不一致。")
    return dict(
        schema="redhandle.fixed.v1.1",
        review_sources=review_sources,
        fixture_id=fixture,
        executable=False,
        mechanism=model,
        grasps=grasps,
        window_limits=LIMITS,
    )


def write_task(data):
    """只新增任务目录。最后写入口文件，避免将部分输出视为有效任务。"""
    directory = TASKS / datetime.now().strftime("task_%Y%m%d_%H%M%S_%f")
    directory.mkdir(parents=True, exist_ok=False)

    def dump(name, obj):
        path = directory / name
        with path.open("x", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)
            f.write("\n")
        return source(path)

    info = {k: v for k, v in data.items() if k not in ("mechanism", "grasps")}
    info.update(confirmed_by_operator=True, saved_at=datetime.now().astimezone().isoformat())
    info["mechanism"] = dump("mechanism_model.json", data["mechanism"])
    info["grasps"] = {k: dump(f"grasp_{k}.json", v) for k, v in data["grasps"].items()}
    dump("task.json", info)
    return directory / "task.json"


def open_task(path):
    path = Path(path)
    info = json.loads(read_json(path))
    if info["schema"] != "redhandle.fixed.v1.1" or info["executable"] is not False:
        raise ValueError("需要本工作站保存的固定支架任务。")

    def verify(entry, name):
        snapshot = path.parent / name
        if source(snapshot)["sha256"] != entry["sha256"]:
            raise ValueError(f"{name} 已更改，应重新绑定。")
        item = json.loads(read_json(snapshot))
        if source(item["path"])["sha256"] != item["sha256"]:
            raise ValueError(f"原始文件内容已改变，请重新选择。{item['path']}")
        return item

    model = verify(info["mechanism"], "mechanism_model.json")
    paths, ends = {"model": model["path"]}, {}
    for state, value in info["grasps"].items():
        if state not in ("A", "B"):
            raise ValueError("未知夹持状态")
        grasp = verify(value, f"grasp_{state}.json")
        paths[state] = grasp["path"]
        if grasp["method"] == "manual":
            ends[state] = grasp["window_s"][1]
    fixture = info.get("fixture_id", "")
    return fixture, paths, ends, review(paths, ends=ends)
