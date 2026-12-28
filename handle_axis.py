"""固定支架双向圆拟合、端点长轴交叉检查及模型敏感性。几何输入单位 mm。"""

from pathlib import Path
import csv

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from handle_task import DIRECTIONS, source, vector
from handle_kinematics import rigid_targets

FEATURES = ("proximal", "centroid")
NAMES = {"proximal": "近端", "centroid": "质心"}
MODES = {
    "joint_proximal": "双向联合 · 近端",
    "joint_centroid": "双向联合 · 质心",
    "A_to_B_proximal": "正向 · 近端",
    "B_to_A_proximal": "反向推算 · 近端",
    "A_to_B_centroid": "正向 · 质心",
    "B_to_A_centroid": "反向推算 · 质心",
}


def unit(x):
    length = np.linalg.norm(x)
    if not np.isfinite(length) or length < 1e-9:
        raise ValueError("退化的轴线或半径。")
    return x / length


def angle_deg(a, b, n):
    a, b = unit(a - n * (a @ n)), unit(b - n * (b @ n))
    return float(np.degrees(np.arctan2(n @ np.cross(a, b), a @ b)))


def record(c, n, r, angle):
    if not (0 < angle < 180 and r > 0 and np.isfinite(r)):
        raise ValueError("A→B 圆弧范围无效，请检查方向和模型。")
    return dict(center_mm=c.tolist(), axis=unit(n).tolist(), radius_mm=float(r), angle_deg=float(angle))


def points_from_csv(path, meta, key, feature):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != meta["takes"][key]["frames"] or any(
        int(row["frame_index"]) != i for i, row in enumerate(rows)
    ):
        raise ValueError(f"{path.name} 帧数或顺序不匹配")
    pos = np.array([[float(row[f"{feature}_base_{v}_mm"]) for v in "xyz"] for row in rows])
    valid = np.array([row["valid"] == "1" for row in rows])
    count = meta["endpoint_frames_each"]
    ends = np.array([np.median(pos[w][valid[w]], axis=0) for w in (slice(count), slice(-count, None))])
    if not np.allclose(ends, meta[feature][key]["endpoint_medians_base_mm"], rtol=0, atol=0.01):
        raise ValueError(f"{path.name} 端点与模型不匹配，不能组合不同次拟合。")
    mask = valid & np.array([row["in_motion"] == "1" for row in rows])
    p = pos[mask]
    fraction = np.array([float(row["chord_fraction"]) for row in rows])[mask]
    if not np.isfinite(p).all() or not np.isfinite(fraction).all():
        raise ValueError("无效的运动采样。")
    bins = np.clip(np.floor(fraction * 16), 0, 15)
    if len(np.unique(bins)) < 8:
        raise ValueError("有效空间覆盖不足 8 个分区。")
    # 同一方向每个进度区间等权，消除手速、停顿及帧率的影响。
    balanced = np.array([np.median(p[bins == b], axis=0) for b in np.unique(bins)])
    return p, np.vstack((ends[0], balanced, ends[-1]))


def joint_circle(parts, ends, initial):
    """以两个方向的分区中位点联合优化圆心、单位轴和半径，不平均两次拟合参数。"""
    n0 = np.array(initial["axis"])
    u = unit(np.cross(n0, np.eye(3)[np.argmin(np.abs(n0))]))
    v = np.cross(n0, u)
    points = np.vstack(parts)
    weight = np.concatenate(
        [np.full(len(group), np.sqrt(len(points) / 2 / len(group))) for group in parts]
    )

    def unpack(x):
        return x[:3], unit(n0 + x[3] * u + x[4] * v), x[5]

    def residual(x):
        c, n, r = unpack(x)
        p = points - c
        return np.r_[weight * (p @ n), weight * (np.linalg.norm(np.cross(p, n), axis=1) - r)]

    x0 = np.r_[initial["center_mm"], 0.0, 0.0, initial["radius_mm"]]
    result = least_squares(residual, x0, loss="soft_l1", f_scale=0.8, x_scale="jac", max_nfev=500)
    if not result.success:
        raise ValueError("双向联合圆拟合未收敛")
    c, n, r = unpack(result.x)
    a, b = np.mean(ends, axis=0) - c
    model = record(c, n, r, angle_deg(a, b, n))
    model["samples"] = len(points)
    model["per_take_circle_rmse_mm"] = []
    for group in parts:
        rel = group - c
        err = np.hypot(rel @ n, np.linalg.norm(np.cross(rel, n), axis=1) - r)
        model["per_take_circle_rmse_mm"].append(float(np.sqrt(np.mean(err**2))))
    return model


def appearance(meta, n):
    """从两端彩色剪影长轴估计姿态变化。投影到假定运动平面，结果仅供交叉检查。"""
    from handle_capture_io import FrameReader, read_capture
    from red_view import detect_red_handle

    result = {}
    for key in DIRECTIONS:
        take = meta["takes"][key]
        folder = Path(take["source"])
        sess, frames, _, _, base_cam = read_capture(folder, key)
        if (
            sess["direction"] != key
            or sess["frame_count"] != meta["takes"][key]["frames"]
            or (meta.get("camera_serial") and sess["camera"]["serial"] != meta["camera_serial"])
            or (take.get("take_id") and sess.get("take_id") != take["take_id"])
            or not np.allclose(sess["mounting"]["T_tcp_cam"], meta["T_tcp_cam_m"])
        ):
            raise ValueError("原始采集、相机或手眼标定与模型不符")
        k = sess["camera"]["color_intrinsics"]
        r = base_cam[:3, :3]
        dirs = []
        for base in (0, sess["frame_count"] - 1):
            axes = []
            for j in (0, 4, 8, 12, 16):
                frame = base - j if base else j
                with FrameReader(folder, sess, frames) as reader:
                    img = reader.read(frame)
                det, _ = detect_red_handle(
                    img,
                    roi=tuple(meta["roi_xywh"]),
                    min_aspect=1.0,
                    min_area=700,
                    saturation_min=meta["saturation_min"],
                )
                if det is None:
                    continue
                y, x = np.nonzero(det.target_mask)
                # 胶套有厚度。先在原图找长轴，再反投影该直线。整块轮廓拉伸到
                # 平面会把胶套厚度当成平面内的宽度，尤其会扭曲 B 位长轴。
                pts = np.column_stack((x, y))
                vals, eig = np.linalg.eigh(np.cov(pts.T))
                if vals[-1] < 2 * vals[0]:
                    continue
                x, y = (pts.mean(axis=0) + np.array([[-1], [1]]) * eig[:, 1]).T
                rays = (
                    np.column_stack(((x - k["ppx"]) / k["fx"], (y - k["ppy"]) / k["fy"], np.ones(len(x))))
                    @ r.T
                )
                denom = rays @ n
                if np.min(np.abs(denom)) < 0.05:
                    continue
                # 透视校正到 n·X=常量的平面，尺度不影响直线方向。
                xy = rays / denom[:, None]
                axis = unit(xy[1] - xy[0])
                axes.append(-axis if axes and axes[0] @ axis < 0 else axis)
            if len(axes) < 3:
                raise ValueError("端点剪影方向不稳定")
            mean = unit(np.mean(axes, axis=0))
            if min(a @ mean for a in axes) < np.cos(np.deg2rad(5)):
                raise ValueError("端点长轴帧间变化超过 5°")
            dirs.append(mean)
        if key == "B_to_A":
            dirs.reverse()
        result[key] = angle_deg(*dirs, n) % 180
    return result


def analyze(model_item, ta, mode, warnings, *, reverse=False):
    meta = model_item["model"]
    folder = Path(model_item["path"]).parent
    paths = [folder / f"{k}_trajectory.csv" for k in DIRECTIONS]
    both = all(p.is_file() for p in paths)
    models, ends, clouds = {}, {}, {}
    if not both:
        warnings.append("缺少双向轨迹 CSV，无法联合拟合。单向模式只能对比已有模型。")
    for feature in FEATURES:
        parts = []
        ends[feature] = []
        for idx, key in enumerate(DIRECTIONS):
            raw = meta[feature][key]
            name = key + "_" + feature
            c = vector(raw["center_base_mm"], (3,), "圆心")
            n = vector(raw["axis_unit_base"], (3,), "轴")
            if not np.isclose(np.linalg.norm(n), 1, atol=0.001):
                raise ValueError("轴方向未归一化")
            models[name] = record(c, n, raw["radius_mm"], (-1) ** idx * raw["signed_sweep_deg"])
            ends[feature].append(
                vector(raw["endpoint_medians_base_mm"], (2, 3), "端点")[:: 1 if idx == 0 else -1]
            )
            if both:
                cloud, part = points_from_csv(paths[idx], meta, key, feature)
                clouds[name] = cloud
                parts.append(part)
        if both:
            models["joint_" + feature] = joint_circle(parts, ends[feature], models["A_to_B_" + feature])
    if mode not in models:
        raise ValueError(
            "双向联合拟合需要 models.json 同目录下的两份 *_trajectory.csv。可选单向模型检查。"
        )
    # 拟合统一为 A→B。反向只翻转一次轴，保持角度幅值和插值进度递增。
    goal = "A" if reverse else "B"
    if reverse:
        for model in models.values():
            model["axis"] = (-np.asarray(model["axis"])).tolist()
        for pair in ends.values():
            for i, points in enumerate(pair):
                pair[i] = points[::-1]
    chosen = models[mode]
    axis = np.array(chosen["axis"])
    center = np.array(chosen["center_mm"])
    feature = mode.split("_")[-1]
    a, b = np.mean(ends[feature], axis=0)
    u = unit((a - center) - axis * ((a - center) @ axis))
    endpoints = {}
    for key, model in models.items():
        theta = np.radians(model["angle_deg"])
        n = np.array(model["axis"])
        c = np.array(model["center_mm"])
        end = rigid_targets(ta, c / 1000, n, [theta])[0]
        endpoints[key] = end
        model[f"tcp_{goal}_mm"] = list(end[:3, 3] * 1000)
        model["axis_delta_deg"] = float(np.degrees(np.arccos(np.clip(axis @ n, -1, 1))))
        model["endpoint_check_mm"] = {}
        rot = Rotation.from_rotvec(n * theta)
        for f in FEATURES:
            ea, eb = np.mean(ends[f], axis=0)
            model["endpoint_check_mm"][f] = float(np.linalg.norm(c + rot.apply(ea - c) - eb))
    for key, t in endpoints.items():
        models[key][f"tcp_{goal}_diff_mm"] = float(np.linalg.norm(t[:3, 3] - endpoints[mode][:3, 3]) * 1000)
        models[key][f"tcp_{goal}_diff_deg"] = float(
            np.degrees(Rotation.from_matrix(t[:3, :3] @ endpoints[mode][:3, :3].T).magnitude())
        )
    deltas = [
        float(abs(models[k + "_centroid"]["angle_deg"] - models[k + "_proximal"]["angle_deg"]))
        for k in DIRECTIONS
    ]
    if max(deltas) > 3:
        warnings.append(
            f"近端与质心的转角差为 {deltas[0]:.2f}° / {deltas[1]:.2f}°，不能据此确定机械终点。"
        )
    try:
        silhouette = appearance(meta, -axis if reverse else axis)
    except Exception as exc:
        silhouette = {}
        warnings.append("未完成端点剪影方向复核。" + str(exc).splitlines()[0][:160])
    if any(abs(ang - chosen["angle_deg"]) > 3 for ang in silhouette.values()):
        warnings.append("端点剪影长轴与候选转角相差超过 3°，需要独立测量铰轴及机械行程。")
    pair = [endpoints[k + "_proximal"] for k in DIRECTIONS]
    diff = np.linalg.norm(pair[0][:3, 3] - pair[1][:3, 3]) * 1000
    if diff > 3:
        warnings.append(f"正向与反向近端模型的预测 TCP 终点相差 {diff:.2f} mm。")
    info = dict(
        selected=mode,
        models=models,
        shape_sweep_deg=silhouette,
        feature_angle_gaps_deg=deltas,
        proximal_tcp_disagreement_mm=float(diff),
        feature=feature,
        source_csv=[source(p) for p in paths] if both else [],
        observed_endpoints_mm=np.mean(ends[feature], axis=0).tolist(),
        feature_radius_unit=u.tolist(),
        agreement=meta[feature]["agreement"],
    )
    return info, clouds
