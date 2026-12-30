"""V2.8 • Offline wrench bias comparison and descriptive load states. No device I/O."""
import numpy as np
from scipy.spatial.transform import Rotation

import handle_dynamic_background as bg
from handle_static import pose_stats

STATES = ("低载荷", "过渡", "径向载荷较高", "轴向载荷较高", "切向阻力候选")
TAIL = 12


def matrix(run, prefix="", names=bg.CHANNELS):
    return np.column_stack([run.data[prefix + c] for c in names])


def correct(run):
    """Estimate a constant tool-frame residual at the TCP, only after open retreat."""
    d, aux = run.data, run.background["aux"]
    tail = slice(-TAIL, None)
    t, opening = d["t_s"][tail], d["opening"][tail]
    if len(t) < TAIL or not np.all(d["phase"][tail] == 5) or "qd_rad_s" not in aux:
        raise ValueError("缺少撤离末段或关节速度")
    if np.ptp(t) < .18 or np.max(np.diff(t)) > .060001 or not np.all((opening >= .95) & (opening <= 1)):
        raise ValueError("末段采样间隔或张爪状态不满足条件")
    tcp = aux["tcp"]
    pose, _ = pose_stats(tcp[tail], aux["qd_rad_s"][tail], opening)
    if pose["motion_flag"]:
        raise ValueError("撤离末段未停稳")
    keep = d["adaptive_flag"][tail] == 0
    if keep.sum() < 9:
        raise ValueError("末段可用帧少于 9 帧")
    raw = matrix(run, "raw_")[tail][keep]
    inv = Rotation.from_rotvec(tcp[tail, 3:][keep]).inv()
    local = np.column_stack([inv.apply(raw[:, i:i+3]) for i in (0, 3)])
    bias = np.median(local, axis=0)
    valid = np.isfinite(tcp[:, 3:]).all(axis=1)
    rot = Rotation.from_rotvec(tcp[valid, 3:])
    corrected = matrix(run)
    corrected[~valid] = np.nan
    corrected[valid] -= np.column_stack([rot.apply(bias[:3]), rot.apply(bias[3:])])
    run.background["corrected"] = corrected
    return dict(available=True, frame="TCP tool axes", bias=bias.tolist(), channels=bg.CHANNELS,
                start_s=float(t[0]), end_s=float(t[-1]), retained=int(keep.sum()), pose=pose,
                mad=np.median(abs(local-bias),axis=0).tolist(),
                note="假定撤离末段空载。使用未来数据，仅供离线对照。")


def rms(w):
    return float(np.sqrt(np.mean(np.sum(w**2, axis=1))))


def comparison(name, original, direct, software=None):
    entry = dict(window=name, samples=len(direct))
    for key, w in (("filtered",original), ("direct",direct), ("software",software)):
        if w is not None:
            entry[key] = dict(F_N=rms(w[:,:3]), M_Nm=rms(w[:,3:]))
    return entry


def diagnostic_windows(run, ref):
    """Independent of the bias window. Open gripper is only a proxy for no contact."""
    if any("reference_s" not in r.background["aux"] for r in (run,ref)):
        return []
    result = []
    for phase, name in ((0,"approach"), (5,"retreat")):
        windows = []
        for r in (run,ref):
            x = r.background["aux"]["reference_s"]
            mask = (r.data["phase"] == phase) & np.isfinite(x)
            if not mask.any():
                break
            end = x[mask].max()
            lo, hi = (1.,5.) if phase == 0 else (end-4.,end-1.)
            ids = np.flatnonzero(mask & (x >= lo) & (x <= hi))
            gap = r.data["opening"][ids]
            if (len(ids) < 10 or np.ptp(x[ids]) < hi-lo-.15 or np.any(np.diff(x[ids]) < 0)
                    or np.max(np.diff(x[ids])) > .061 or not np.all((gap >= .95) & (gap <= 1))):
                break
            y = np.column_stack((matrix(r)[ids], r.background["corrected"][ids]))
            if not np.isfinite(y).all():
                break
            grid, i = np.unique(x[ids],return_index=True)
            windows.append((grid,y[i]))
        if len(windows) == 2:
            (x,y),(u,z) = windows
            use = (x >= u[0]) & (x <= u[-1])
            if use.sum() >= 10:
                diff = y[use] - np.column_stack([np.interp(x[use],u,v) for v in z.T])
                result.append(comparison(name,y[use,:6],diff[:,:6],diff[:,6:]))
    return result


def classify(t, w):
    """Local RMS in a centred 150 ms window, with run-relative descriptive thresholds."""
    left = np.searchsorted(t,t-.075)
    right = np.searchsorted(t,t+.075,side="right")
    power = np.vstack([np.zeros(4),np.cumsum(w**2,axis=0)])
    ft,fr,fa,tau = np.sqrt(np.maximum(0,(power[right]-power[left])/(right-left)[:,None])).T
    total = np.sqrt(ft**2+fr**2+fa**2)
    limits = dict(low_N=max(.20,float(np.percentile(total,25))),
                  lateral_N=max(.25,float(np.percentile(np.maximum(fr,fa),60))),
                  tangent_N=max(.15,float(np.percentile(ft,75))),
                  torque_Nm=max(.01,float(np.percentile(tau,75))))
    code = np.ones(len(t),int)
    high = np.maximum(fr,fa) >= limits["lateral_N"]
    code[high] = np.where(fr[high] >= fa[high],2,3)
    code[total < limits["low_N"]] = 0
    code[(ft >= limits["tangent_N"]) & (tau >= limits["torque_Nm"]) & (ft >= .6*total)] = 4
    # Require sustained evidence, including for segments at the two boundaries.
    edges = np.r_[0,np.flatnonzero(np.diff(code))+1,len(t)]
    for i,j in zip(edges,edges[1:]):
        if t[j-1]-t[i] < .1-1e-8:
            code[i:j] = 1
    return code, limits


def recognize(run, ids):
    d = run.data
    w = matrix(run,"comp_",bg.PROJECTED)[ids]
    if not np.isfinite(w).all():
        return
    t = d["t_s"][ids]
    x = d["progress_deg"][ids]
    code, limits = classify(t,w)
    d["operation_code"] = np.full(len(run.rotation),np.nan)
    d["operation_code"][ids] = code
    edges = np.r_[0,np.flatnonzero(np.diff(code))+1,len(t)]
    segments = []
    for i,j in zip(edges,edges[1:]):
        peak = i+np.argmax(abs(w[i:j,3]))
        segments.append(dict(code=int(code[i]), state=STATES[code[i]], samples=int(j-i),
                             start_s=float(t[i]),end_s=float(t[j-1]),start_deg=float(x[i]),
                             end_deg=float(x[j-1]),peak_at_deg=float(x[peak]),tau_Nm=float(w[peak,3]),
                             **{k:float(np.max(abs(w[i:j,h]))) for h,k in enumerate(
                                 ("abs_Ft_N","abs_Fr_N","abs_Fa_N"))}))
    p = np.argmax(abs(w[:,3]))
    run.report["operation"] = dict(method="direct",limits=limits,window_s=.15,min_span_s=.1,
                                  peak_at_deg=float(x[p]),tau_Nm=float(w[p,3]),segments=segments,
                                  note="按指令进度识别相对载荷状态，不能判定锁紧、滑移或成功。")


def analyze(runs):
    refs = {}
    for r in runs:
        role = r.report.get("background",{}).get("role")
        if role not in ("reference","validation","contact"):
            continue
        if role == "reference":
            refs[str(r.path)] = r
        try:
            r.report["software_zero"] = correct(r)
        except ValueError as exc:
            r.report["software_zero"] = dict(available=False, reason=str(exc))
    for r in runs:
        entry = r.report.get("background",{})
        if entry.get("role") not in ("validation","contact"):
            continue
        ref = refs[entry["reference"]]
        ids = np.flatnonzero(np.isfinite(r.data["comp_Fx_N"]))
        direct = matrix(r,"comp_")[ids]
        soft = None
        if all("corrected" in k.background for k in (r,ref)):
            x = r.data["progress_deg"][ids]
            u,v = bg.model(ref, ref.background["corrected"][ref.rotation])
            soft = r.background["corrected"][ids] - np.column_stack([np.interp(x,u,c) for c in v.T])
            cols = list(bg.CHANNELS)
            values = soft
            if "comp_Ft_N" in r.data:
                values = np.column_stack((soft,bg.project(r.report["geometry"],r.background["aux"]["tcp"][ids],soft)))
                cols.extend(bg.PROJECTED)
            for c,y in zip(cols,values.T):
                r.data["soft_comp_"+c] = np.full(len(r.rotation),np.nan)
                r.data["soft_comp_"+c][ids] = y
        else:
            r.report["notes"].append("未对比软件零偏，" + "、".join(
                label+k.report["software_zero"]["reason"] for label,k in (("本组",r),("基准",ref))
                if not k.report["software_zero"]["available"])+"。")
        metrics = [comparison("rotation",matrix(r)[ids],direct,soft)]
        if "comp_Ft_N" in r.data:
            for method, prefix in (("direct","comp_"), ("software","soft_comp_")):
                if method in metrics[0]:
                    metrics[0][method].update({k:float(np.sqrt(np.mean(r.data[prefix+k][ids]**2)))
                                               for k in bg.PROJECTED})
        if soft is not None:
            metrics.extend(diagnostic_windows(r,ref))
        r.report["compensation_rms"] = metrics
        if entry["role"] == "contact" and "comp_Ft_N" in r.data:
            recognize(r,ids)


def export(folder,runs,save_rows):
    rows, states = [], []
    for r in runs:
        entry = r.report.get("background",{})
        base = dict(trial=r.path.parent.name, direction=r.report["direction"],role=entry.get("role"),
                    reference=entry.get("reference"))
        for m in r.report.get("compensation_rms",[]):
            for method in ("filtered","direct","software"):
                if method in m:
                    rows.append(dict(**base,window=m["window"],samples=m["samples"],method=method,
                                     rms_F_N=m[method]["F_N"],rms_M_Nm=m[method]["M_Nm"],
                                     **{"rms_"+k:m[method].get(k) for k in bg.PROJECTED}))
        for segment in r.report.get("operation",{}).get("segments",[]):
            states.append(dict(**base,method="direct",**segment))
    if rows:
        save_rows(folder/"compensation_comparison.csv",rows)
    if states:
        save_rows(folder/"operation_states.csv",states)
