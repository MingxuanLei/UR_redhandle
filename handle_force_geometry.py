"""Reconstruct the linked hinge model without importing hardware modules."""
from pathlib import Path
import hashlib
import json

import numpy as np

ROOT = Path(__file__).resolve().parent


def verified(name, expected):
    path = (ROOT / name).resolve()
    if not path.is_file() and path.parent.name:
        # Project moved with its data folders.
        for folder in ("handle_tasks", "handle_plans"):
            if folder in path.parts:
                path = ROOT / folder / path.parent.name / path.name
                break
    if not path.is_file():
        raise ValueError(f"找不到 {path.parent.name}/{path.name}")
    if not expected or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"{path.name} 校验不一致")
    return path


def axis_for(meta):
    task = meta.get("task", {})
    direction = meta["direction"]
    if direction not in ("A_to_B", "B_to_A"):
        raise ValueError("方向未知")
    if "full" in task:
        full = verified(task["full"], task["full_sha256"])
        with np.load(full, allow_pickle=False) as src:
            task = json.loads(str(src["metadata_json"]))
    if task:
        if task["direction"] != direction:
            raise ValueError("完整任务方向不匹配")
        plan, expected = task["plan"], task["report_sha256"]
    else:
        plan, expected = meta["plan"], meta["hashes"][1]
    path = verified(Path(plan).with_name("report.json"), expected)
    report = json.loads(path.read_text(encoding="utf-8-sig"))
    if report["direction"] != direction:
        raise ValueError("规划报告方向不匹配")
    data = report["axis"]
    model = data["models"][data["selected"]]
    n = np.asarray(model["axis"], float)
    center = np.asarray(model["center_mm"], float)
    angle = float(model["angle_deg"])
    if (n.shape != (3,) or center.shape != (3,) or not np.isfinite(center).all()
            or not np.isclose(np.linalg.norm(n), 1, atol=.001) or not 0 < angle < 180):
        raise ValueError("铰轴模型参数无效")
    # Common positive sense A -> B for all projections.
    n = n / np.linalg.norm(n) * (1 if direction == "A_to_B" else -1)
    return dict(report=str(path), sha256=expected, model=data["selected"],
                n_A_to_B=n.tolist(), center_mm=center.tolist(), travel_deg=angle)


def geometry(meta, t, actual, target, theta, raw, filtered):
    info = axis_for(meta)
    n = np.array(info["n_A_to_B"])
    c = np.array(info["center_mm"]) / 1000
    p, goal = actual[:, :3], target[:, :3]
    if not all(np.isfinite(x).all() for x in (p, goal, theta)):
        raise ValueError("旋转位置或角度缺失")

    def radial(x):
        offset = x-c
        v = offset - np.outer(offset @ n, n)
        length = np.linalg.norm(v, axis=1)
        if np.min(length) < 1e-5:
            raise ValueError("TCP 过于接近轴线")
        return v / length[:, None], length

    er, radius = radial(p)
    ref, radius0 = radial(goal)
    et = np.cross(n, er)
    angle_ref = np.rad2deg(theta)
    if meta["direction"] == "B_to_A":
        angle_ref = info["travel_deg"] - angle_ref
    # Pair the measured TCP with the same reference ray, even for partial runs.
    delta = np.rad2deg(np.arctan2(np.cross(ref, er) @ n, (ref * er).sum(axis=1)))
    if np.ptp(radius0) > .001 or np.ptp((goal-c) @ n) > .001:
        raise ValueError("参考轨迹与铰轴不匹配")
    a = dict(angle_deg=angle_ref + delta, reference_deg=angle_ref,
             radial_mm=(radius-radius0)*1000, axial_mm=(p-goal) @ n * 1000,
             error_mm=np.linalg.norm(p-goal, axis=1)*1000)
    for prefix, w in (("raw_", raw), ("", filtered)):
        f = w[:, :3]
        a[prefix+"Ft_N"] = (et*f).sum(axis=1)
        a[prefix+"Fr_N"] = (er*f).sum(axis=1)
        a[prefix+"Fa_N"] = f @ n
        a[prefix+"tau_Nm"] = (w[:, 3:] + np.cross(p-c, f)) @ n
    info.update(tcp_radius_mm=float(np.median(radius0)*1000),
                radial_rms_mm=float(np.sqrt(np.mean(a["radial_mm"]**2))),
                axial_rms_mm=float(np.sqrt(np.mean(a["axial_mm"]**2))),
                assumption="基系表达、力矩关于实际 TCP。轴向统一为 A 到 B。角度由 TCP 估计。")
    if len(t) >= 20 and np.ptp(theta) > .1 and np.max(np.diff(t)) < .04:
        def errors(ms):
            shifted = np.column_stack([np.interp(t-ms*.001, t, x) for x in goal.T])
            return np.linalg.norm(p-shifted, axis=1)*1000
        ms = min(range(151), key=lambda k: np.mean(errors(k)**2))
        a["aligned_mm"] = errors(ms)
        info.update(best_shift_ms=ms, raw_p95_mm=float(np.percentile(a["error_mm"], 95)),
                    aligned_p95_mm=float(np.percentile(a["aligned_mm"], 95)))
    return a, info
