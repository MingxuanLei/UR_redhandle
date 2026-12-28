"""Offline diagnostics. Keep raw observations, query timing and missing values distinct."""
import csv

import numpy as np

from handle_multisource import SOURCES, TIMING, TORQUE

JOINTS = ("joint_current", "joint_target_moment", TORQUE)
LABELS = ("法兰", "电流", "目标力矩", "补偿力矩")
FIELDS = ("index_0", "t_s", "robot_s", "phase", "kind", "TCP_F_N", "TCP_M_Nm",
          "flange_F_N", "flange_M_Nm", "TCP_jump_N", "TCP_jump_Nm", "flange_jump_N",
          "flange_jump_Nm", "current_jump_A", "target_jump_Nm", "torque_norm_Nm",
          "torque_delta_ms", "previous_interval_s")


def load(src, aux, size, notes):
    for key in (*SOURCES, TORQUE, *TIMING):
        if key not in src:
            continue
        try:
            arr = np.asarray(src[key], float)
            if arr.shape != ((size,) if key in TIMING else (size, 6)):
                raise ValueError
            arr[~np.isfinite(arr)] = np.nan
            aux[key] = arr
        except (TypeError, ValueError):
            notes.append(f"{key} 格式异常，已略过该通道。")


def norm(x):
    return np.linalg.norm(x, axis=1)


def jump(x, continuous):
    # Symmetric local change, only when the two neighbours are trustworthy.
    y = np.full(len(x), np.nan)
    y[1:-1] = norm(x[1:-1] - .5*(x[:-2]+x[2:]))
    y[~continuous] = np.nan
    return y


def diagnostics(meta, aux, raw, data, components):
    t, stamp, phase = (data[k] for k in ("t_s", "robot_s", "phase"))
    missing = np.full_like(raw, np.nan)
    valid = {}
    for k in (*SOURCES, TORQUE):
        x = aux.get(k, missing)
        valid[k] = int(np.isfinite(x).all(axis=1).sum())
        if k in aux:
            names = components if k == "wrench_raw" else range(1,7)
            prefix = "flange" if k == "wrench_raw" else k
            data.update({f"{prefix}_{name}": col for name, col in zip(names, x.T)})
    for k in TIMING:
        if k in aux:
            data[k] = aux[k]
    dt = np.diff(stamp)
    linked = (dt <= 1.5*np.median(dt)) & (phase[:-1] == phase[1:])
    continuous = np.r_[False, linked[:-1] & linked[1:], False]
    candidate = data["isolated_8N"].astype(bool)
    single = candidate & continuous
    data["spike_8N"] = single.astype(int)
    data["uncertain_8N"] = (candidate & ~continuous).astype(int)
    flange = aux.get("wrench_raw", missing)
    signals = dict(TCP_F_N=data["raw_F_N"], TCP_M_Nm=data["raw_M_Nm"],
                   flange_F_N=norm(flange[:,:3]), flange_M_Nm=norm(flange[:,3:]),
                   TCP_jump_N=jump(raw[:,:3], continuous), TCP_jump_Nm=jump(raw[:,3:], continuous),
                   flange_jump_N=jump(flange[:,:3], continuous), flange_jump_Nm=jump(flange[:,3:], continuous),
                   current_jump_A=jump(aux.get("joint_current", missing), continuous),
                   target_jump_Nm=jump(aux.get("joint_target_moment", missing), continuous),
                   torque_norm_Nm=norm(aux.get(TORQUE, missing)),
                   torque_delta_ms=aux.get("torque_delta_ms", np.full(len(t), np.nan)))
    for k,v in signals.items():
        if np.isfinite(v).any():
            data[k] = v
    events = []
    last = None
    for i in np.flatnonzero(candidate):
        event = dict(index_0=int(i), t_s=float(t[i]), robot_s=float(stamp[i]), phase=int(phase[i]),
                     kind="单帧" if single[i] else "边界或间隙待复核",
                     previous_interval_s=None)
        if single[i]:
            if last is not None:
                event["previous_interval_s"] = float(t[i]-last)
            last = t[i]
        for k,v in signals.items():
            event[k] = float(v[i]) if np.isfinite(v[i]) else None
        events.append(event)
    intervals = np.diff(t[single])
    # Summarise both the spikes and ordinary frames for the same physical quantity.
    comparison = {}
    for k,v in signals.items():
        if "jump" not in k:
            continue
        groups = {}
        for label, mask in (("single", single), ("other", continuous & ~candidate)):
            values = v[mask & np.isfinite(v)]
            groups[label] = dict(n=len(values), median=float(np.median(values)) if len(values) else None,
                                 p95=float(np.percentile(values,95)) if len(values) else None)
        comparison[k] = groups
    return dict(valid=valid, payload=meta.get("payload"), tcp_offset_m_rad=meta.get("tcp_offset_m_rad"),
                tcp_offset_source=meta.get("tcp_offset_source"), ft_zero=meta.get("ft_zero"),
                torque_query=meta.get("torque_query"), sources=meta.get("force_sources"),
                timing=meta.get("timing"), events=events, comparison=comparison,
                isolated=int(single.sum()), uncertain=int((candidate & ~continuous).sum()),
                median_interval_s=float(np.median(intervals)) if len(intervals) else None,
                method="原始 TCP 合力单帧 >8 N，两侧均不超过 8 N。同阶段且间隔不超过中位数的 1.5 倍。"
                       "jump 为向量与两邻帧均值之差的范数。仅描述时间关联。")


def source_table(runs):
    for r in runs:
        m = r.report["multi"]
        payload = m.get("payload") or {}
        row = dict(trial=r.path.parent.name, direction=r.report.get("direction"),
                   samples=r.report["samples"], duration_s=r.report["duration_s"],
                   gaps=r.report["quality"]["gaps"], isolated=m["isolated"], uncertain=m["uncertain"],
                   median_interval_s=m["median_interval_s"], mass_kg=payload.get("mass_kg"),
                   cog_m=payload.get("cog_m"), inertia_kg_m2=payload.get("inertia_kg_m2"),
                   tcp_offset_m_rad=m["tcp_offset_m_rad"], zero_success=(m["ft_zero"] or {}).get("success"))
        row.update({k+"_frames":v for k,v in m["valid"].items()})
        a = r.report["adaptive"]
        row.update({"adaptive_"+k:a[k] for k in ("factor","repair","candidates","eligible","corrected",
                   "unassessed","interval_count","intervals_820ms","median_interval_s","torque_initial_zero")})
        row.update({"flange_"+k:a["flange"].get(k) for k in ("status","median","bias_N","k_N","rms_N")})
        for signal, groups in m["comparison"].items():
            for label, stats in groups.items():
                for measure, value in stats.items():
                    row[f"{signal}_{label}_{measure}"] = value
        yield row


def write_events(path, report):
    with path.open("x", newline="", encoding="utf-8-sig") as f:
        out = csv.DictWriter(f, fieldnames=FIELDS)
        out.writeheader()
        out.writerows(report["events"])


def caption(report):
    m = report["multi"]
    v = m["valid"]
    counts = "  ·  ".join(f"{name} {v[key]} 帧" if v[key] else f"{name} 未采集"
                          for name,key in zip(LABELS, (*SOURCES, TORQUE)))
    payload = m.get("payload") or {}
    mass = payload.get("mass_kg")
    info = f"负载 {mass:g} kg" if isinstance(mass,(float,int)) else "负载未知"
    return counts + "  ·  " + info


def tool_text(report):
    m = report["multi"]
    payload = m.get("payload") or {}
    def fmt(values):
        return "未知" if values is None else str(values)
    return "\n".join((caption(report),
                      "TCP 偏置 (m, rad)  " + fmt(m["tcp_offset_m_rad"]),
                      "重心 (m)  " + fmt(payload.get("cog_m")),
                      "惯量 (kg·m²)  " + fmt(payload.get("inertia_kg_m2")),
                      "控制器清零  " + ("已确认" if (m["ft_zero"] or {}).get("success") else "无成功记录")))
