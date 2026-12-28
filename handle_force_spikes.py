"""Offline spike screening for V2.7.4. No device or motion dependencies."""
import csv
import numpy as np
from scipy.spatial.transform import Rotation

WINDOW = 21
# These are diagnostic floors for vector deviations, not robot limits.
FLOORS = dict(force=.8, moment=.020, flange_force=.8, flange_moment=.020,
              current=.25, target=.10)
EVENT_FIELDS = ("index_0","t_s","robot_s","phase","channels","decision","corrected",
                "raw_F_N","repaired_F_N","raw_M_Nm","repaired_M_Nm",
                "force_dev","force_limit","moment_dev","moment_limit",
                "flange_force_dev","flange_force_limit","flange_moment_dev","flange_moment_limit",
                "current_dev","current_limit",
                "target_dev","target_limit","modulo_ms","interval_s")


def norm(v):
    return np.linalg.norm(v, axis=-1)


def segments(stamp, phase):
    dt = np.diff(stamp)
    edges = (dt > 1.5*np.median(dt)) | (phase[1:] != phase[:-1])
    return np.split(np.arange(len(stamp)), np.flatnonzero(edges)+1)


def deviations(x, floor, factor):
    """Vector distances from the component median within the local time segment."""
    size = len(x)
    empty = np.full(size,np.nan)
    if size < 7:
        return empty, empty.copy()
    width = min(size,WINDOW)
    # Shift windows inward at segment endpoints. Never fabricate padding samples.
    windows = np.lib.stride_tricks.sliding_window_view(x, width, axis=0).transpose(0,2,1)
    good = np.isfinite(windows).all(axis=2)
    usable = good.sum(axis=1) >= max(7, (width+1)//2)
    centers = np.full((len(windows), x.shape[1]),np.nan)
    limits = np.full(len(windows),np.nan)
    if usable.any():
        v = np.where(good[usable,:,None],windows[usable],np.nan)
        centers[usable] = np.nanmedian(v,axis=1)
        dist = norm(v-centers[usable,None,:])
        med = np.nanmedian(dist,axis=1)
        mad = np.nanmedian(abs(dist-med[:,None]),axis=1)
        limits[usable] = np.maximum(floor, med+factor*1.4826*mad)
    index = np.clip(np.arange(size)-width//2,0,len(windows)-1)
    return norm(x-centers[index]), limits[index]


def flange_check(meta, aux, raw, data):
    """Diagnostic fit on three force components only. Never change payload or TCP."""
    flange = aux.get("wrench_raw")
    if flange is None or not np.isfinite(flange).all(axis=1).any():
        return dict(status="缺少法兰反馈")
    center = np.nanmedian(flange,axis=0)
    data["flange_center_F_N"] = norm(flange[:,:3]-center[:3])
    data["flange_center_M_Nm"] = norm(flange[:,3:]-center[3:])
    result = dict(median=center.tolist())
    offset = meta.get("tcp_offset_m_rad")
    if "tcp" not in aux or not isinstance(offset,list) or len(offset)!=6:
        return dict(result,status="缺少 TCP 位姿或活动偏置")
    ok = np.isfinite(flange).all(1) & np.isfinite(aux["tcp"]).all(1)
    if ok.sum()<20:
        return dict(result,status="有效帧不足")
    try:
        offset = np.asarray(offset,float)
        if offset.shape != (6,) or not np.isfinite(offset).all():
            raise ValueError
        base_to_flange = Rotation.from_rotvec(offset[3:])*Rotation.from_rotvec(aux["tcp"][ok,3:]).inv()
    except (TypeError,ValueError):
        return dict(result,status="TCP 偏置格式异常")
    z = base_to_flange.apply([0,0,1])
    diff = flange[ok,:3] - base_to_flange.apply(raw[ok,:3])
    dz = z-z.mean(0)
    spread = float(np.sqrt(np.mean(norm(dz)**2)))
    result.update(direction_spread=spread, samples=int(ok.sum()))
    if spread < .05:
        return dict(result,status="姿态变化不足，仅展示中位数偏置")
    k = float(np.sum(dz*(diff-diff.mean(0)))/np.sum(dz*dz))
    b = np.mean(diff-k*z,axis=0)
    residual = norm(diff-b-k*z)
    data["flange_residual_N"] = np.full(len(raw),np.nan)
    data["flange_residual_N"][ok] = residual
    return dict(result,status="同组坐标变换拟合",bias_N=b.tolist(),k_N=k,
                rms_N=float(np.sqrt(np.mean(residual**2))))


def screen(stamp, phase, raw, aux, meta, repair=True, factor=6.):
    if not 2 <= factor <= 12:
        raise ValueError("MAD 倍数须在 2～12 之间")
    n = len(stamp)
    fixed = raw.copy()
    data = {}
    sources = dict(force=raw[:,:3],moment=raw[:,3:])
    if "wrench_raw" in aux:
        sources.update(flange_force=aux["wrench_raw"][:,:3],flange_moment=aux["wrench_raw"][:,3:])
    for name,key in (("current","joint_current"),("target","joint_target_moment")):
        if key in aux:
            sources[name] = aux[key]
    for key in FLOORS:
        for suffix in ("_dev","_limit"):
            data[key+suffix] = np.full(n,np.nan)
    spans = segments(stamp,phase)
    for span in spans:
        for key,values in sources.items():
            dev,limit = deviations(values[span],FLOORS[key],factor)
            data[key+"_dev"][span] = dev
            data[key+"_limit"][span] = limit
    flags = {k:data[k+"_dev"]>data[k+"_limit"] for k in FLOORS}
    candidate = flags["force"] | flags["moment"]
    corrected = np.zeros(n,bool)
    eligible = np.zeros(n,bool)
    edge = np.zeros(n,bool)
    intervals = np.full(n,np.nan)
    modulo = np.round(np.mod(stamp*1000,102.4),5)%102.4
    events = []
    reasons = {}
    for span in spans:
        edge[span[[0,-1]]] = True
        prev = None
        for i in span[candidate[span]]:
            if prev is not None:
                intervals[i] = stamp[i]-stamp[prev]
            prev = i
            kinds = [k for k in ("force","moment") if flags[k][i]]
            if edge[i]:
                reason = "边界"
            elif candidate[i-1] or candidate[i+1]:
                reason = "连续异常"
            elif not all(np.isfinite(data[k+"_dev"][i-1:i+2]).all()
                         and np.isfinite(data[k+"_limit"][i-1:i+2]).all()
                         for k in ("current","target",*("flange_"+j for j in kinds))):
                reason = "对照不足"
            elif any(flags[k][i-1:i+2].any() for k in ("current","target")):
                reason = "关节同期突变"
            elif not all(flags["flange_"+k][i] for k in kinds):
                reason = "法兰未同步"
            elif any(norm(sources[k][i+1]-sources[k][i-1]) > .65*data[k+"_dev"][i]
                     for k in kinds):
                reason = "两侧未恢复"
            else:
                eligible[i] = True
                reason = "孤立候选"
                if repair:
                    ratio = (stamp[i]-stamp[i-1])/(stamp[i+1]-stamp[i-1])
                    for k,cols in (("force",slice(3)),("moment",slice(3,6))):
                        if k in kinds:
                            fixed[i,cols] = raw[i-1,cols]+ratio*(raw[i+1,cols]-raw[i-1,cols])
                    corrected[i] = True
            reasons[reason] = reasons.get(reason,0)+1
            row = dict(index_0=int(i), t_s=float(stamp[i]-stamp[0]),robot_s=float(stamp[i]),
                       phase=int(phase[i]),channels="+".join(kinds),decision=reason,
                       corrected=int(corrected[i]),raw_F_N=float(norm(raw[i,:3])),
                       repaired_F_N=float(norm(fixed[i,:3])),raw_M_Nm=float(norm(raw[i,3:])),
                       repaired_M_Nm=float(norm(fixed[i,3:])),modulo_ms=float(modulo[i]),
                       interval_s=float(intervals[i]) if np.isfinite(intervals[i]) else None)
            for key in EVENT_FIELDS:
                if key in data:
                    row[key] = float(data[key][i]) if np.isfinite(data[key][i]) else None
            events.append(row)
    data.update(force_flag=flags["force"].astype(int),moment_flag=flags["moment"].astype(int),
                adaptive_flag=candidate.astype(int),repairable=eligible.astype(int),
                repaired_flag=corrected.astype(int),segment_edge=edge.astype(int),
                modulo_ms=modulo,event_interval_s=intervals)
    first_zero = np.zeros(n,bool)
    if "joint_torque" in aux:
        q = aux["joint_torque"]
        ids = np.flatnonzero(np.isfinite(q).all(axis=1))
        if len(ids)>1 and not q[ids[0]].any() and q[ids[1:]].any():
            first_zero[ids[0]] = True
    data["torque_initial_zero"] = first_zero.astype(int)
    gaps = intervals[np.isfinite(intervals)]
    report = dict(window_frames=WINDOW, factor=float(factor), floors=FLOORS, repair=bool(repair),
                  candidates=len(events),eligible=int(eligible.sum()), corrected=int(corrected.sum()),
                  force_candidates=int(flags["force"].sum()),moment_candidates=int(flags["moment"].sum()),
                  method="分段局部向量偏离，阈值为中位数加 factor × 1.4826 × MAD，并设置下限。仅对满足多源条件的单帧组按时间线性插值。",
                  recovery_ratio=.65,min_segment_frames=7,
                  unassessed=int(np.isnan(data["force_limit"]).sum()),
                  reasons=reasons,events=events,torque_initial_zero=bool(first_zero.any()),
                  flange=flange_check(meta,aux,raw,data),
                  median_interval_s=float(np.median(gaps)) if len(gaps) else None,
                  intervals_820ms=int(np.count_nonzero(abs(gaps-.82)<=.020001)),
                  interval_count=len(gaps),period_probe_ms=102.4)
    return fixed,data,report


def write_events(path,report):
    with path.open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=EVENT_FIELDS)
        writer.writeheader()
        writer.writerows(report["events"])
