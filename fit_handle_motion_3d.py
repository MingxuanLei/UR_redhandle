#!/usr/bin/env python3
"""Offline RGB-D handle fitting, no robot connection. Lengths in mm, angles in degrees.

Run with the pytorch environment: python fit_handle_motion_3d.py
Each direction is fitted independently. The opposite capture is only scored,
never registered or refitted during scoring. A visual surface proxy is not a TCP.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from handle_capture_io import FrameReader, read_capture
import numpy as np
from scipy.optimize import least_squares
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.ticker import MaxNLocator
import plotly.graph_objects as go

from red_view import detect_red_handle, robust_depth_m, pose6_to_transform

ROOT = Path(__file__).resolve().parent
CAPTURES = ROOT / "handle_motion_captures"
DIRECTIONS = ("A_to_B", "B_to_A")
LABELS = ("A → B", "B → A")
FEATURES = ("proximal", "centroid")
COLORS = ("#007B80", "#C4531A")
INK = "#18354A"
ENDS = 24
SATURATION_MIN = 150  # reject low-saturation red pixels on fingers near the grip
EDGE_MARGIN = 0.03
EDGE_WINDOW = 5
EDGE_SUPPORT = 3
EDGE_PAD = 2
BINS = 16
MIN_OCCUPIED = 12
COARSE_BINS = BINS // 2
MAX_PROGRESS_STEP = 0.20  # exploratory fit only if no jump spans over 1/5 of the image chord


def save_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        for row in rows:
            w.writerow(
                {k: ("" if isinstance(v, float) and not np.isfinite(v) else v) for k, v in row.items()}
            )


def spatial_sampling(progress, idx, direction, strict=False):
    """Retain the original 16 bins when possible. Never synthesize missing samples."""
    p = np.clip(progress[idx], 0.0, 1.0)
    fine = np.minimum((p * BINS).astype(int), BINS - 1)
    counts = np.bincount(fine, minlength=BINS)
    occupied = np.count_nonzero(counts)
    coarse = fine // 2
    coarse_count = len(np.unique(coarse))
    steps = np.abs(np.diff(p))
    peak = int(np.argmax(steps))
    jump = float(steps[peak])
    limited = occupied < MIN_OCCUPIED
    description = (
        f"{direction}: {len(idx)} 个运动测点，细分覆盖 {occupied}/{BINS}，"
        f"粗分覆盖 {coarse_count}/{COARSE_BINS}，最大相邻进度变化 {jump:.1%}"
        f"（第 {idx[peak]} 到 {idx[peak+1]} 帧）"
    )
    if jump > MAX_PROGRESS_STEP or (limited and (strict or coarse_count < COARSE_BINS)):
        if jump > MAX_PROGRESS_STEP:
            reason = f"相邻变化超过 {MAX_PROGRESS_STEP:.0%}"
        elif strict:
            reason = f"严格模式要求至少 {MIN_OCCUPIED}/{BINS} 段"
        else:
            reason = "粗分仍有空段"
        raise ValueError(f"{description}。{reason}。请检查遮挡和识别跳变，放慢中途切换后重录该方向。")
    used = COARSE_BINS if limited else BINS
    print(f"[sampling] {description}")
    if limited:
        print(f"[warning] {direction} 中间采样稀疏，改用 {used} 段加权，仅供探索性分析。未插值补帧。")
    return (coarse if limited else fine), dict(
        quality="sparse" if limited else "standard",
        nominal_counts=counts.tolist(),
        nominal_occupied=int(occupied),
        bins_used=used,
        max_progress_step=jump,
        max_step_frames=idx[peak : peak + 2].tolist(),
    )


def motion_interval(progress, valid):
    """Confirm boundaries with local support, without smoothing the 3D observations."""
    middle = valid & (progress >= EDGE_MARGIN) & (progress <= 1 - EDGE_MARGIN)
    votes = np.convolve(middle.astype(int), np.ones(EDGE_WINDOW, dtype=int), mode="same")
    confirmed = np.flatnonzero(middle & (votes >= EDGE_SUPPORT))
    if len(confirmed) < 10:
        raise ValueError(f"连续运动证据不足，仅 {len(confirmed)} 个中间测点通过确认，至少需要 10 个。")
    first, last = int(confirmed[0]), int(confirmed[-1])
    n = len(progress)
    if first < ENDS or last >= n - ENDS:
        raise ValueError(
            f"运动侵入首尾静止段。第 {first}–{last} 帧持续处于行程中间，"
            f"前后各需保留 {ENDS} 帧。请检查手部遮挡及起止停留时间。"
        )
    # Padding must not consume frames used for the two stationary references.
    lo = max(ENDS, first - EDGE_PAD)
    hi = min(n - ENDS - 1, last + EDGE_PAD)
    idx = np.flatnonzero(valid[lo : hi + 1]) + lo
    gaps = np.diff(idx)
    if gaps.max() > 5:
        j = int(np.argmax(gaps))
        raise ValueError(
            f"第 {idx[j]+1}–{idx[j+1]-1} 帧连续缺少有效三维测点。"
            "请检查红色区域、深度值和机器人时间匹配。"
        )
    isolated = np.flatnonzero(middle & ((np.arange(n) < lo) | (np.arange(n) > hi)))
    return idx, dict(
        confirmed_first_last=[first, last],
        window_first_last=[lo, hi],
        isolated_outside_frames=isolated.tolist(),
    )


def extract(path, direction, args):
    meta, frames, sync, hand, _ = read_capture(path, direction)
    with FrameReader(path, meta, frames) as reader:
        return _extract(path, direction, args, meta, frames, sync, hand, reader)


def _extract(path, direction, args, meta, frames, sync, T, reader):
    cam = meta["camera"]
    if cam["depth_alignment"] != "color" or cam["depth_format"] != "Z16":
        raise ValueError("Expected color-aligned Z16")
    intr = cam["color_intrinsics"]
    if np.any(np.abs(intr["coefficients"]) > 1e-8):
        raise ValueError("Nonzero color distortion: use SDK deprojection before fitting.")
    times = np.array([float(row["color_timestamp_ms"]) for row in frames])
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Nonmonotonic RGB timestamps")
    times = (times - times[0]) / 1000
    samples = []
    for i, row in enumerate(frames):
        rgb, z = reader.read(i), reader.read(i, depth=True)
        s = sync.get(i)
        synced = bool(
            s and s["sync_ok"] == "1" and s["frame_host_monotonic_ns"] == row["host_monotonic_ns"]
        )
        if synced:
            pose = [
                float(s["tcp_" + name]) for name in ("x_m", "y_m", "z_m", "rx_rad", "ry_rad", "rz_rad")
            ]
            base_cam = pose6_to_transform(pose) @ T
        det, _ = detect_red_handle(
            rgb,
            roi=tuple(args.roi),
            min_aspect=1.0,
            min_area=700,
            saturation_min=args.saturation_min,
        )
        points = {}
        if det is not None:
            points["centroid"] = det.center
            y, x = np.nonzero(det.target_mask)
            uv = np.column_stack((x, y))
            if len(uv) >= args.patch:
                # The seed is only a 2D sorting reference, never the fitted pivot.
                dist2 = ((uv - args.seed) ** 2).sum(axis=1)
                points["proximal"] = uv[np.argsort(dist2, kind="stable")[: args.patch]].mean(axis=0)
        rec = dict(
            frame_index=i,
            time_s=times[i],
            sync_ok=int(synced),
            delta_ms=s["delta_ms"] if s else "",
            area_px=det.area_px if det else 0,
        )
        for name in FEATURES:
            u, v = points.get(name, (np.nan, np.nan))
            depth, count = None, 0
            if name in points:
                depth, count = robust_depth_m(
                    z, det.target_mask, (u, v), cam["depth_scale_m_per_unit"], radius=8
                )
            xyz = base = np.full(3, np.nan)
            if depth is not None and synced:
                xyz = (
                    1000
                    * depth
                    * np.array([(u - intr["ppx"]) / intr["fx"], (v - intr["ppy"]) / intr["fy"], 1.0])
                )
                base = base_cam[:3, :3] @ xyz + 1000 * base_cam[:3, 3]
            fields = [
                "u",
                "v",
                "depth_n",
                "cam_x_mm",
                "cam_y_mm",
                "cam_z_mm",
                "base_x_mm",
                "base_y_mm",
                "base_z_mm",
            ]
            rec.update({name + "_" + k: val for k, val in zip(fields, (u, v, count, *xyz, *base))})
        samples.append(rec)

    def col(name, fields):
        return np.array([[r[name + "_" + k] for k in fields] for r in samples])

    P = {name: col(name, ("base_x_mm", "base_y_mm", "base_z_mm")) for name in FEATURES}
    valid = np.all(np.isfinite(np.column_stack(list(P.values()))), axis=1)
    uv = col("proximal", ("u", "v"))
    n_start, n_end = valid[:ENDS].sum(), valid[-ENDS:].sum()
    if min(n_start, n_end) < ENDS * 0.75:
        raise ValueError(f"首尾静止段有效测点不足，起点 {n_start}/{ENDS}，终点 {n_end}/{ENDS}。")
    start = np.median(uv[:ENDS][valid[:ENDS]], axis=0)
    end = np.median(uv[-ENDS:][valid[-ENDS:]], axis=0)
    chord = end - start
    if np.linalg.norm(chord) < 30:
        raise ValueError("Endpoints too close. Check ROI, seed and direction.")
    # Progress only segments and balances samples. It is not the rotation angle.
    progress = (uv - start) @ chord / (chord @ chord)
    idx, segmentation = motion_interval(progress, valid)
    lo, hi = segmentation["window_first_last"]
    print(
        f"[motion] {direction} 运动区间 {lo}–{hi} 帧，"
        f"有效测点 {valid.sum()}/{len(frames)}，区间外孤立越界 {len(segmentation['isolated_outside_frames'])} 帧"
    )
    bins, sampling = spatial_sampling(progress, idx, direction, getattr(args, "strict_coverage", False))
    for i, rec in enumerate(samples):
        rec.update(valid=int(valid[i]), chord_fraction=progress[i], in_motion=int(lo <= i <= hi))
    return dict(
        path=path,
        meta=meta,
        frames=frames,
        rows=samples,
        times=times,
        P=P,
        valid=valid,
        idx=idx,
        bins=bins,
        segmentation=segmentation,
        sampling=sampling,
        uv=uv,
        direction=direction,
    )


def norm(a):
    return np.linalg.norm(a, axis=-1)


def project(P, model):
    """Closest point on the circle and on its finite, endpoint-limited arc."""
    q = P - model["center"]
    h = q @ model["normal"]
    x, y = q @ model["e1"], q @ model["e2"]
    radial = np.hypot(x, y) - model["radius"]
    angle = np.arctan2(y, x)
    clipped = np.clip(angle, *sorted((0.0, model["sweep"])))
    on_arc = curve(model, clipped)
    return dict(
        plane_mm=h,
        radial_mm=radial,
        circle_mm=np.hypot(h, radial),
        arc_mm=norm(P - on_arc),
        angle_deg=np.degrees(angle),
        closest=on_arc,
    )


def curve(model, theta):
    return model["center"] + model["radius"] * (
        np.outer(np.cos(theta), model["e1"]) + np.outer(np.sin(theta), model["e2"])
    )


def fit_circle(P, weights, sign):
    # Equal total weight per occupied progress bin and one vote per endpoint.
    w = weights / np.sum(weights)
    origin = w @ P
    Q = P - origin
    _, singular, V = np.linalg.svd(Q * np.sqrt(w[:, None]), full_matrices=False)
    if singular[1] < 0.3 or singular[1] < 1.25 * singular[2]:
        raise ValueError(f"Poorly constrained plane: singular values {singular}")
    xy = Q @ V[:2].T
    A = np.column_stack((2 * xy, np.ones(len(xy))))
    init = np.linalg.lstsq(A * np.sqrt(w[:, None]), (xy**2).sum(axis=1) * np.sqrt(w), rcond=None)[0]
    c0 = init[:2]
    r0 = np.median(norm(xy - c0))
    result = least_squares(
        lambda p: np.sqrt(weights) * (norm(xy - p[:2]) - p[2]),
        [*c0, r0],
        bounds=([-np.inf, -np.inf, 0], np.inf),
    )
    if not result.success:
        raise ValueError(result.message)
    center = origin + result.x[:2] @ V[:2]
    normal = V[2].copy()
    start = P[0] - center
    e1 = start - normal * (normal @ start)
    e1 /= norm(e1)
    if sign * np.dot(P[-1] - center, np.cross(normal, e1)) < 0:
        normal *= -1
    e2 = np.cross(normal, e1)
    sweep = np.arctan2((P[-1] - center) @ e2, (P[-1] - center) @ e1)
    return dict(
        center=center,
        normal=normal,
        radius=result.x[2],
        e1=e1,
        e2=e2,
        sweep=sweep,
        singular_mm=singular,
        line_origin=origin,
        line_direction=V[0],
    )


def rmse(values):
    return float(np.sqrt(np.mean(values**2)))


def scores(P, model):
    d = project(P, model)
    q = P - model["line_origin"]
    line_dist = norm(q - np.outer(q @ model["line_direction"], model["line_direction"]))
    return dict(
        n=len(P),
        line_rmse_mm=rmse(line_dist),
        **{k + "_rmse_mm": rmse(d[k + "_mm"]) for k in ("plane", "radial", "circle", "arc")},
        arc_p95_mm=np.percentile(d["arc_mm"], 95),
        arc_max_mm=max(d["arc_mm"]),
    )


def fit_take(t, name, *, balance=True):
    P, valid, idx = t["P"][name], t["valid"], t["idx"]
    ends = np.array([np.median(P[sl][valid[sl]], axis=0) for sl in (slice(ENDS), slice(-ENDS, None))])
    b = t["bins"]
    w = 1 / np.bincount(b)[b] if balance else np.full(len(idx), len(np.unique(b)) / len(idx))
    weights = np.r_[1.0, w, 1.0]
    model = fit_circle(
        np.vstack((ends[0], P[idx], ends[1])), weights, 1 if t["direction"] == DIRECTIONS[0] else -1
    )
    model["ends"] = ends
    return model


def compare(takes, name):
    models = [fit_take(t, name) for t in takes]
    summary = {}
    for i, (t, m) in enumerate(zip(takes, models)):
        other = takes[1 - i]
        summary[t["direction"]] = dict(
            center_base_mm=m["center"],
            axis_unit_base=m["normal"],
            radius_mm=m["radius"],
            signed_sweep_deg=np.degrees(m["sweep"]),
            endpoint_medians_base_mm=m["ends"],
            plane_singular_mm=m["singular_mm"],
            basis_u=m["e1"],
            basis_v=m["e2"],
            same_direction=scores(t["P"][name][t["idx"]], m),
            opposite_direction=scores(other["P"][name][other["idx"]], m),
        )
        local, cross = [project(t["P"][name], mod) for mod in (m, models[1 - i])]
        for j, row in enumerate(t["rows"]):
            row.update({name + "_" + key: val[j] for key, val in local.items() if key != "closest"})
            row.update({name + "_fit_" + k + "_mm": v for k, v in zip("xyz", local["closest"][j])})
            row[name + "_opposite_arc_mm"] = cross["arc_mm"][j]
    a, b = models
    summary["agreement"] = dict(
        center_distance_mm=norm(a["center"] - b["center"]),
        axis_angle_deg=np.degrees(np.arccos(np.clip(abs(a["normal"] @ b["normal"]), 0, 1))),
        radius_diff_mm=abs(a["radius"] - b["radius"]),
        endpoint_A_B_distance_mm=norm(a["ends"] - b["ends"][::-1]),
    )
    return models, summary


def sensitivity(t, name):
    """Compare time weighting and progress weighting. Keep the same endpoint votes."""
    alt = fit_take(t, name, balance=False)
    return dict(
        radius_mm=alt["radius"],
        sweep_deg=np.degrees(alt["sweep"]),
        center_base_mm=alt["center"],
        arc_rmse_mm=scores(t["P"][name][t["idx"]], alt)["arc_rmse_mm"],
    )


def style():
    for family in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC"):
        if any(f.name == family for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = family
            break
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.unicode_minus": False,
            "axes.edgecolor": "#BDD0D9",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": "#526B7B",
            "ytick.color": "#526B7B",
            "axes.grid": True,
            "grid.color": "#E0E9ED",
            "axes.axisbelow": True,
            "legend.frameon": False,
            "figure.facecolor": "white",
        }
    )


def heading(fig, title, sub):
    fig.text(0.05, 0.95, title, size=19, weight="bold", va="top")
    fig.text(0.05, 0.885, sub, size=11, va="top", color="#526B7B")


def segmentation_figure(takes, out):
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.2))
    fig.subplots_adjust(left=0.085, right=0.96, bottom=0.115, top=0.765, hspace=0.48)
    heading(
        fig,
        "运动区间检查",
        "灰色为首尾参考段，彩色底纹为拟合窗口。虚线表示 3% 与 97% 的边界，红圈为窗口外孤立越界帧。",
    )
    for i, (a, t) in enumerate(zip(axes, takes)):
        p = np.array([row["chord_fraction"] for row in t["rows"]]) * 100
        p[~t["valid"]] = np.nan
        seg = t["segmentation"]
        lo, hi = seg["window_first_last"]
        isolated = seg["isolated_outside_frames"]
        a.axvspan(-0.5, ENDS - 0.5, color="#E5EAF0")
        a.axvspan(len(p) - ENDS - 0.5, len(p) - 0.5, color="#E5EAF0")
        a.axvspan(lo - 0.5, hi + 0.5, color=COLORS[i], alpha=0.1)
        for edge in (EDGE_MARGIN, 1 - EDGE_MARGIN):
            a.axhline(100 * edge, ls="--", lw=0.9, color="#7A899A")
        a.plot(p, ".-", color=COLORS[i], ms=3, lw=1.3)
        a.scatter(isolated, p[isolated], edgecolors="#CC394B", facecolors="none", s=65, zorder=5)
        a.set(xlim=(-0.5, len(p) - 0.5), ylabel="图像行程 / %", xlabel="帧编号")
        a.set_title(
            f"{LABELS[i]}     第 {lo}–{hi} 帧    ·    {len(t['idx'])} 个有效运动测点", loc="left"
        )
    fig.savefig(out / "segmentation.png", dpi=145)
    plt.close(fig)


def sampling_figure(takes, out):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.subplots_adjust(left=0.08, right=0.965, bottom=0.12, top=0.78, hspace=0.59, wspace=0.21)
    heading(
        fig,
        "运动采样覆盖检查",
        "左图每个点代表一帧，右图按相同的 16 段统计。红色空圈表示该段没有观测点。",
    )
    for i, (t, color) in enumerate(zip(takes, COLORS)):
        ix = t["idx"]
        p = np.clip([t["rows"][j]["chord_fraction"] for j in ix], 0, 1)
        info = t["sampling"]
        a, b = axes[i]
        a.plot(t["times"][ix], p * 100, ".-", lw=1.2, ms=6, color=color)
        u, v = info["max_step_frames"]
        a.axvspan(t["times"][u], t["times"][v], color="#C63342", alpha=0.18)
        a.set(xlabel="自录制开始 / s", ylabel="图像行程 / %", ylim=(-5, 105))
        a.set_title(
            f'{LABELS[i]}    最大相邻变化 {info["max_progress_step"]:.1%}（第 {u}–{v} 帧）',
            loc="left",
            pad=10,
        )
        x = np.arange(1, BINS + 1)
        counts = np.array(info["nominal_counts"])
        bars = b.bar(x, counts, color=color, width=0.72)
        b.bar_label(bars, labels=[str(k) if k else "" for k in counts], padding=2)
        b.scatter(
            x[counts == 0], np.zeros(np.sum(counts == 0)), edgecolors="#C63342", facecolors="none", lw=2
        )
        b.set(xticks=x, xlabel="行程分段序号", ylabel="观测帧数", ylim=(-0.8, max(counts) * 1.22))
        b.yaxis.set_major_locator(MaxNLocator(integer=True))
        b.grid(axis="x", visible=False)
        label = "  ·  采样稀疏，仅供探索" if info["quality"] == "sparse" else ""
        b.set_title(
            f'覆盖 {info["nominal_occupied"]}/{BINS} 段    拟合采用 {info["bins_used"]} 段{label}',
            loc="left",
            pad=10,
        )
    fig.text(
        0.08,
        0.033,
        "行程按近根部测点在图像起终点连线上的投影计算，不代表真实铰轴角度。合并分段只改变权重，不补造观测。",
        color="#526B7B",
    )
    fig.savefig(out / "sampling.png", dpi=145)
    plt.close(fig)


def tracking(takes, out):
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.55))
    heading(
        fig,
        "01   视觉跟踪位置与遮挡",
        "青色十字为近根部测点，黄色空心圆为红色区域质心。时间来自彩色图像时间戳，帧号从 0 开始。",
    )
    fig.subplots_adjust(left=0.082, right=0.97, bottom=0.11, top=0.77, wspace=0.05, hspace=0.34)
    for i, t in enumerate(takes):
        mid = t["idx"][np.argmin(np.abs([t["rows"][j]["chord_fraction"] - 0.5 for j in t["idx"]]))]
        for j, k in enumerate((0, mid, len(t["frames"]) - 1)):
            a = axes[i, j]
            r = t["rows"][k]
            with FrameReader(t["path"], t["meta"], t["frames"]) as reader:
                img = reader.read(k)
            a.imshow(img[:, :, ::-1])
            a.scatter(
                r["centroid_u"], r["centroid_v"], s=100, edgecolors="#FFDE43", facecolors="none", lw=2
            )
            a.scatter(r["proximal_u"], r["proximal_v"], s=155, c="#00FFEB", marker="+", lw=2.3)
            a.set(xlim=(320, 638), ylim=(263, 58), xticks=[], yticks=[])
            a.set_title(
                f'{("起点","运动中","终点")[j]}    ·    第 {k} 帧    /    {t["times"][k]:.2f} s', size=10
            )
            if not j:
                a.set_ylabel(LABELS[i], color=COLORS[i], fontsize=14, weight="bold")
    fig.text(
        0.05,
        0.038,
        "两个测点均由可见轮廓计算。手指遮挡、视角变化和深度空洞都可能改变测点位置。",
        color="#526B7B",
    )
    fig.savefig(out / "tracking.png", dpi=155)
    plt.close(fig)


def coverage_notice(takes):
    sparse = [label for label, t in zip(LABELS, takes) if t["sampling"]["quality"] == "sparse"]
    return "    |    " + "、".join(sparse) + " 采样稀疏，仅供探索" if sparse else ""


def overview(takes, models, summary, out):
    fig = plt.figure(figsize=(13.3, 7.4))
    heading(
        fig,
        "02   三维空间圆弧拟合与圆心位置" + coverage_notice(takes),
        "两组数据独立拟合。下图为基坐标系 X–Z 等比例投影，误差按完整三维距离计算。",
    )
    gs = fig.add_gridspec(1, 2, left=0.067, right=0.97, bottom=0.145, top=0.765, wspace=0.22)
    axes = [fig.add_subplot(gs[0, k]) for k in range(2)]
    axes[0].set_title("运动段局部放大   /   散点为观测，实线为拟合", loc="left", pad=15)
    axes[1].set_title("圆心位置   /   虚线连接圆心与拟合弧端点", loc="left", pad=15)
    for i, (t, m, c) in enumerate(zip(takes, models, COLORS)):
        P = t["P"]["proximal"][t["idx"]]
        path = curve(m, np.linspace(0, m["sweep"], 200))
        a = axes[0]
        a.scatter(
            P[:, 0], P[:, 2], s=23, facecolors="none", edgecolors=c, alpha=0.8, marker=("o", "s")[i]
        )
        a.plot(
            path[:, 0],
            path[:, 2],
            color=c,
            lw=2.2,
            label=f'{LABELS[i]}    RMSE  {summary[t["direction"]]["same_direction"]["arc_rmse_mm"]:.2f} mm',
        )
        a = axes[1]
        a.plot(path[:, 0], path[:, 2], color=c, lw=2.5, label=f'{LABELS[i]}    R = {m["radius"]:.1f} mm')
        x, _, z = m["center"]
        a.scatter(x, z, s=90, color=c, marker="X")
        for pt in path[[0, -1]]:
            a.plot([pt[0], x], [pt[2], z], ls="--", lw=1.05, color=c, alpha=0.7)
        # Separate callouts when the two projected centers coincide.
        dy = -14 if z <= models[1 - i]["center"][2] else 14
        if z == models[1 - i]["center"][2]:
            dy = (-14, 14)[i]
        a.annotate(
            LABELS[i],
            (x, z),
            xytext=(15, dy),
            textcoords="offset points",
            va="center",
            color=c,
            arrowprops=dict(arrowstyle="-", color=c, lw=0.85),
        )
    for a in axes:
        a.set_xlabel("基座 X / mm")
        a.set_ylabel("基座 Z / mm")
        a.margins(0.13, 0.18)
        a.set_aspect("equal", adjustable="datalim")
        a.legend(loc="upper left")
    for s, p in zip("AB", models[0]["ends"]):
        axes[0].annotate(
            s,
            (p[0], p[2]),
            xytext=(12, 15) if s == "A" else (-16, -10),
            textcoords="offset points",
            weight="bold",
        )
    v = summary["agreement"]
    fig.text(
        0.067,
        0.05,
        f'两圆心三维距离   {v["center_distance_mm"]:.2f} mm          轴方向夹角   {v["axis_angle_deg"]:.2f}°          半径差   {v["radius_diff_mm"]:.2f} mm          圆心为外推估计，未测量真实铰轴。',
        size=11,
    )
    fig.savefig(out / "fit_overview.png", dpi=160)
    plt.close(fig)


def validation(takes, results, out):
    fig, axes = plt.subplots(2, 2, figsize=(13.3, 8.4))
    heading(
        fig,
        "03   跨方向验证与测点对照" + coverage_notice(takes),
        "上排给出运动帧到有限圆弧的三维距离。下排比较同一批帧的不同模型，数值越小越好。",
    )
    fig.subplots_adjust(left=0.07, right=0.965, bottom=0.13, top=0.785, hspace=0.75, wspace=0.24)
    for i, t in enumerate(takes):
        a = axes[0, i]
        idx = t["idx"]
        for tag, ls, j in (("arc_mm", "-", i), ("opposite_arc_mm", "--", 1 - i)):
            y = [t["rows"][k]["proximal_" + tag] for k in idx]
            a.plot(t["times"][idx], y, lw=1.9, ls=ls, color=COLORS[j], label=f"用 {LABELS[j]} 拟合")
        a.set_title(f"观测方向   {LABELS[i]}      /      {len(idx)} 帧", loc="left", pad=12)
        a.set(xlabel="自采集开始 / s", ylabel="三维误差 / mm")
        a.set_ylim(0, None)
        a.xaxis.set_major_locator(MaxNLocator(6))
        a.legend(fontsize=9, ncol=2, loc="upper right")
        b = axes[1, i]
        b.set_title(f"拟合数据   {LABELS[i]}", loc="left", pad=10)
        stats = [results[key][t["direction"]] for key in FEATURES]
        for j, (key, metric, txt, color) in enumerate(
            [
                (0, "line_rmse_mm", "直线 · 近根部", "#91A6B4"),
                (1, "arc_rmse_mm", "圆弧 · 红色质心", "#AE769C"),
                (0, "arc_rmse_mm", "圆弧 · 近根部", COLORS[i]),
            ]
        ):
            vals = [stats[key][s][metric] for s in ("same_direction", "opposite_direction")]
            bars = b.bar(np.arange(2) + (j - 1) * 0.22, vals, 0.205, label=txt, color=color)
            b.bar_label(bars, fmt="%.2f", padding=3, size=9)
        b.set_xticks([0, 1], ["本方向拟合", "反方向验证"])
        b.set_ylabel("RMSE / mm")
        b.legend(fontsize=9, loc="upper left")
        b.grid(axis="x", visible=False)
    for row in axes:
        ymax = max(a.get_ylim()[1] for a in row) * 1.24
        for a in row:
            a.set_ylim(0, ymax)
    fig.text(
        0.07,
        0.044,
        "验证时冻结原方向的模型，直接评价另一段轨迹。两次实测共用同一机位，尚未引入外部真值或独立重复试验。",
        color="#526B7B",
    )
    fig.savefig(out / "validation.png", dpi=150)
    plt.close(fig)


def sensitivity_figure(takes, summary, out):
    fig, ax = plt.subplots(1, 2, figsize=(13.4, 5.9), gridspec_kw={"width_ratios": [1.22, 1]})
    fig.subplots_adjust(left=0.075, right=0.96, top=0.735, bottom=0.2, wspace=0.24)
    heading(
        fig,
        "04   角度变化与取样权重的影响" + coverage_notice(takes),
        "两段曲线各自以 A 状态为零度，角度来自拟合圆弧。右图仅改变运动帧权重，保留相同的端点约束。",
    )
    for i, (t, c) in enumerate(zip(takes, COLORS)):
        d = summary[t["direction"]]
        alt = d["sensitivity_equal_frame_weights"]
        idx = t["idx"]
        angles = np.array([t["rows"][j]["proximal_angle_deg"] for j in idx])
        if i:
            angles -= d["signed_sweep_deg"]
        ax[0].plot(
            t["times"][idx] - t["times"][idx[0]], angles, ".-", color=c, label=LABELS[i], lw=1.6, ms=5
        )
        vals = [d["radius_mm"], alt["radius_mm"]]
        bars = ax[1].bar(np.arange(2) + (i - 0.5) * 0.29, vals, 0.28, color=c, label=LABELS[i])
        ax[1].bar_label(bars, fmt="%.2f", padding=4)
    ax[0].set(xlabel="距本段运动首帧 / s", ylabel="近根部测点拟合角度 / °")
    ax[0].legend(loc="upper center", ncol=2)
    ax[0].set_ylim(top=ax[0].get_ylim()[1] * 1.22)
    ax[1].set_xticks([0, 1], ["按运动进度分组等权", "运动帧逐帧等权"])
    ax[1].set_ylabel("拟合半径 / mm")
    ax[1].grid(axis="x", visible=False)
    ax[1].set_ylim(0, ax[1].get_ylim()[1] * 1.25)
    ax[1].legend(loc="upper center", ncol=2)
    fig.text(
        0.075,
        0.05,
        "局部测点会随遮挡及视角改变。曲线反映观测角度的估计值，尚未通过机构编码器或独立标记验证。",
        color="#526B7B",
    )
    fig.savefig(out / "sensitivity.png", dpi=150)
    plt.close(fig)


def interactive(takes, models, out):
    fig = go.Figure()
    for i, (t, m, c) in enumerate(zip(takes, models, COLORS)):
        idx = t["idx"]
        P = t["P"]["proximal"][idx]
        err = project(P, m)["arc_mm"]
        fig.add_trace(
            go.Scatter3d(
                x=P[:, 0],
                y=P[:, 1],
                z=P[:, 2],
                mode="markers",
                name=LABELS[i] + "   实测",
                marker=dict(size=4, color=c, opacity=0.8),
                customdata=np.c_[idx, t["times"][idx], err],
                hovertemplate="帧 %{customdata[0]:.0f} · %{customdata[1]:.3f} s<br>X %{x:.2f}　Y %{y:.2f}　Z %{z:.2f} mm<br>误差 %{customdata[2]:.2f} mm<extra></extra>",
            )
        )
        path = curve(m, np.linspace(0, m["sweep"], 150))
        fig.add_trace(
            go.Scatter3d(
                x=path[:, 0],
                y=path[:, 1],
                z=path[:, 2],
                mode="lines",
                name=LABELS[i] + "   拟合弧",
                line=dict(color=c, width=6),
            )
        )
        axis = m["center"] + np.outer([-32, 0, 32], m["normal"])
        fig.add_trace(
            go.Scatter3d(
                x=axis[:, 0],
                y=axis[:, 1],
                z=axis[:, 2],
                mode="lines+markers",
                name=LABELS[i] + "   估计轴线与圆心",
                marker=dict(size=[0, 6, 0], color=c),
                line=dict(color=c, width=4, dash="dash"),
            )
        )
    fig.update_layout(
        title="UR5e 基坐标系  |  近根部测点与独立拟合圆弧" + coverage_notice(takes),
        scene=dict(
            aspectmode="data",
            xaxis_title="X (mm)",
            yaxis_title="Y (mm)",
            zaxis_title="Z (mm)",
            camera=dict(eye=dict(x=0.55, y=-1.7, z=0.55)),
        ),
        font=dict(family="Microsoft YaHei, sans-serif", color=INK),
        margin=dict(l=15, r=15, t=75, b=55),
        annotations=[
            dict(
                x=0.5,
                y=-0.05,
                xref="paper",
                yref="paper",
                showarrow=False,
                text="拖动旋转，滚轮缩放，点击图例隐藏曲线。测点为可见表面估计，不可直接用作机器人轨迹。",
            )
        ],
    )
    fig.write_html(str(out / "trajectory_3d.html"), include_plotlyjs=True, config={"displaylogo": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a-to-b", type=Path, help="Path to an A_to_B take (default: latest)")
    parser.add_argument("--b-to-a", type=Path, help="Path to a B_to_A take (default: latest)")
    parser.add_argument("--out", type=Path, default=ROOT / "handle_motion_results")
    parser.add_argument(
        "--strict-coverage",
        action="store_true",
        help="Reject sparse captures instead of using coarse progress bins",
    )
    parser.add_argument(
        "--roi", nargs=4, type=int, default=[360, 65, 275, 157], metavar=("X", "Y", "W", "H")
    )
    parser.add_argument("--seed", nargs=2, type=int, default=[416, 222], metavar=("U", "V"))
    parser.add_argument(
        "--saturation-min",
        type=int,
        default=SATURATION_MIN,
        help="Minimum HSV saturation for the red grip (default: 150, previous: 100)",
    )
    parser.add_argument(
        "--patch", type=int, default=600, help="Number of red pixels nearest to the seed"
    )
    args = parser.parse_args()
    if args.patch < 30:
        parser.error("Patch requires at least 30 pixels")
    if not 0 <= args.saturation_min <= 255:
        parser.error("--saturation-min must be in [0, 255]")
    takes = []
    for k, path in zip(DIRECTIONS, (args.a_to_b, args.b_to_a)):
        if not path:
            paths = sorted(p for p in CAPTURES.glob("*_" + k) if p.is_dir())
            if not paths:
                parser.error(f"No {k} session in {CAPTURES}")
            path = paths[-1]
        print("Reading", path)
        try:
            takes.append(extract(path, k, args))
        except (ValueError, OSError, KeyError, TypeError) as exc:
            parser.error(f"{path.name}  {exc}")
    if takes[0]["meta"]["camera"]["serial"] != takes[1]["meta"]["camera"]["serial"]:
        parser.error("Different camera serials. Verify the setup first.")
    if not np.allclose(*[t["meta"]["mounting"]["T_tcp_cam"] for t in takes]):
        parser.error("Mismatched hand-eye calibrations")
    args.out.mkdir(exist_ok=True, parents=True)
    result = {
        "units": "mm, degrees, seconds; UR base frame",
        "fixture_id": "",  # 兼容旧模型结构。历史标签只随各自的采集来源保存。
        "camera_serial": takes[0]["meta"]["camera"]["serial"],
        "T_tcp_cam_m": takes[0]["meta"]["mounting"]["T_tcp_cam"],
        "serial_verified": all(t["meta"]["mounting"].get("serial_verified", False) for t in takes),
        "roi_xywh": args.roi,
        "image_sorting_seed_px": args.seed,
        "proximal_red_pixels": args.patch,
        "saturation_min": args.saturation_min,
        "segmentation_policy": dict(
            margin=EDGE_MARGIN, window=EDGE_WINDOW, support=EDGE_SUPPORT, padding=EDGE_PAD
        ),
        "endpoint_frames_each": ENDS,
        "progress_bins": BINS,
        "coverage_policy": dict(
            min_occupied=MIN_OCCUPIED,
            coarse_bins=COARSE_BINS,
            max_progress_step=MAX_PROGRESS_STEP,
            strict=args.strict_coverage,
        ),
        "sparse_directions": [t["direction"] for t in takes if t["sampling"]["quality"] == "sparse"],
        "notes": [
            "Exploratory analysis only. No ground truth. Not a TCP or control trajectory.",
            "Each model includes its own stationary endpoints. Opposite scores use the other take without registration.",
            "Arc errors are 3D distances to a finite arc. Same-set evaluation uses unweighted transition frames.",
            "Signed sweep uses A to B as positive. Each visual point approximates a visible surface, not a rigid marker.",
        ],
        "takes": {},
    }
    for t in takes:
        ix = t["idx"][[0, -1]]
        result["takes"][t["direction"]] = dict(
            source=str(t["path"].resolve()),
            take_id=t["meta"].get("take_id", ""),
            fixture_id=t["meta"].get("fixture_id", ""),
            robot_ip=t["meta"]["robot"].get("ip"),
            handeye_path=t["meta"]["mounting"].get("handeye_path"),
            matched_frames=t["meta"]["robot"].get("matched_frames"),
            reference_T_base_tcp_m=t["meta"]["mounting"]["reference_T_base_tcp"],
            frames=len(t["rows"]),
            valid_frames=int(t["valid"].sum()),
            motion_first_last=ix,
            motion_time_s=t["times"][ix],
            segmentation=t["segmentation"],
            occupied_bins=len(np.unique(t["bins"])),
            sampling=t["sampling"],
        )
    metrics = []
    for name in FEATURES:
        fitted, report = compare(takes, name)
        if name == "proximal":
            models = fitted
        for t in takes:
            direction = t["direction"]
            d = report[direction]
            d["sensitivity_equal_frame_weights"] = sensitivity(t, name)
            for which in ("same_direction", "opposite_direction"):
                test = (
                    direction
                    if which == "same_direction"
                    else DIRECTIONS[1 - DIRECTIONS.index(direction)]
                )
                metrics.append(
                    dict(
                        feature=name,
                        fit=direction,
                        evaluate=test,
                        fit_bins=t["sampling"]["bins_used"],
                        fit_quality=t["sampling"]["quality"],
                        evaluation_quality=result["takes"][test]["sampling"]["quality"],
                        **d[which],
                    )
                )
            print(
                f'{name} {direction}: R={d["radius_mm"]:.2f} mm, sweep={d["signed_sweep_deg"]:.2f} deg, '
                f'RMSE={d["same_direction"]["arc_rmse_mm"]:.3f} mm, opposite={d["opposite_direction"]["arc_rmse_mm"]:.3f} mm'
            )
        result[name] = report
    for t in takes:
        save_rows(args.out / (t["direction"] + "_trajectory.csv"), t["rows"])
    save_rows(args.out / "validation.csv", metrics)
    (args.out / "models.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False, default=lambda a: a.tolist())
        + "\n",
        encoding="utf-8",
    )
    style()
    segmentation_figure(takes, args.out)
    sampling_figure(takes, args.out)
    tracking(takes, args.out)
    overview(takes, models, result["proximal"], args.out)
    validation(takes, result, args.out)
    sensitivity_figure(takes, result["proximal"], args.out)
    interactive(takes, models, args.out)
    print("Results:", args.out)


if __name__ == "__main__":
    main()
