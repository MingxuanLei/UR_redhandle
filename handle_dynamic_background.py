"""Offline, trajectory-specific dynamic free-space control experiments."""
import json
import numpy as np
from scipy.spatial.transform import Rotation

AUTO = "autonomous_v2_5"
FREE = "dynamic_free"
CHANNELS = ("Fx_N", "Fy_N", "Fz_N", "Mx_Nm", "My_Nm", "Mz_Nm")
PROJECTED = ("Ft_N", "Fr_N", "Fa_N", "tau_Nm")


def kind(meta):
    if meta.get("mode") != AUTO:
        return ""
    return meta.get("experiment_type", "legacy")


def label(meta):
    return {FREE: "动态空载", "contact": "接触", "legacy": "旧记录·按接触"}.get(kind(meta), "")


def finished(meta):
    return not meta.get("failed") and meta.get("completed",
        kind(meta) == "legacy" and "任务回放完成" in meta.get("result","")) is True


def prepare(meta, aux, data, settings):
    """Keep matching information separate from the original analysis columns."""
    if not kind(meta):
        return None
    try:
        if settings["relative"]:
            raise ValueError("请关闭相对夹持基线后重新分析")
        if kind(meta) not in (FREE, "contact", "legacy"):
            raise ValueError("实验类型未知")
        if not finished(meta):
            raise ValueError("未确认完整回放")
        direction = meta["direction"]
        playback = meta["playback"]
        speeds = [float(playback[k+"_percent"]) for k in ("grasp","rotation","retreat")]
        if direction not in ("A_to_B","B_to_A") or not meta["ip"] or len(meta["sha256"]) != 64:
            raise ValueError("任务信息无效")
        zero = meta.get("ft_zero") or {}
        if (zero or meta.get("zero_requested")) and not zero.get("success"):
            raise ValueError("未确认清零成功")
        zero_pose = np.asarray(zero["before"]["tcp"],float) if zero else None
        if zero_pose is not None and (zero_pose.shape != (6,) or not np.isfinite(zero_pose).all()):
            raise ValueError("清零位姿无效")
        tool = np.array([meta["payload"]["mass_kg"], *meta["payload"]["cog_m"],
                         *meta["tcp_offset_m_rad"]],float)
        if tool.shape != (10,) or not np.isfinite(tool).all():
            raise ValueError("工具数据缺失")
        sel = data["phase"] == 2
        t = data["t_s"][sel]
        x = np.rad2deg(aux["theta_ref_rad"][sel])
        gap = aux["opening"][sel]
        tcp = aux["tcp"][sel]
        if (len(t)<10 or np.max(np.diff(t)) > .06 or not np.isfinite(x).all()
                or np.min(np.diff(x)) < -1e-8 or x[0] > .5 or np.ptp(x)<1
                or abs(np.ptp(t) - playback["rotation_s"]) > max(.3, .05*playback["rotation_s"])):
            raise ValueError("旋转覆盖、时长或采样间隔异常")
        if not np.isfinite(speeds).all() or min(speeds) <= 0:
            raise ValueError("速度信息无效")
        if (not np.isfinite(tcp).all() or not np.isfinite(gap).all() or np.ptp(gap) > .02
                or gap.min()<0 or gap.max()>1):
            raise ValueError("旋转位姿或夹爪反馈异常")
        data["progress_deg"] = np.where(sel,np.rad2deg(aux["theta_ref_rad"]),np.nan)
        key = dict(direction=direction, task_sha256=meta["sha256"], ip=meta["ip"],
                   speed_percent=speeds, tool=tool.tolist(), inertia=meta["payload"].get("inertia_kg_m2"),
                   zeroed=bool(zero), zero_pose=zero_pose.tolist() if zero else None,
                   opening=float(np.median(gap)), rotation_s=float(np.ptp(t)))
        return dict(key=key, tcp=tcp)
    except (KeyError, IndexError, TypeError, ValueError) as e:
        return dict(error=f"无法配对：{e}")


def mismatch(a,b):
    for key, name in (("direction","方向"),("task_sha256","任务"),("ip","UR 地址"),
                      ("speed_percent","速度"),("inertia","惯量"),("zeroed","清零方式")):
        if a[key] != b[key]:
            return name+"不一致"
    if not np.allclose(a["tool"],b["tool"],rtol=0,atol=1e-6):
        return "TCP 或负载不一致"
    if abs(a["rotation_s"]-b["rotation_s"]) > max(.15,.03*a["rotation_s"]):
        return "实测旋转时长不一致"
    if abs(a["opening"]-b["opening"]) > .01:
        return "夹爪开度不一致"
    if a["zeroed"]:
        u,v = np.array(a["zero_pose"]),np.array(b["zero_pose"])
        deg = (Rotation.from_rotvec(u[3:]).inv()*Rotation.from_rotvec(v[3:])).magnitude()
        if np.linalg.norm(u[:3]-v[:3]) > .005 or deg > np.deg2rad(1):
            return "清零位姿不一致"
    return ""


def curve(run):
    return (run.data["progress_deg"][run.rotation],
            np.column_stack([run.data[k][run.rotation] for k in CHANNELS]))


def model(run, y_override=None):
    x,y = curve(run)
    if y_override is not None:
        y = y_override
    grid, idx = np.unique(x, return_inverse=True)
    values = np.stack([np.bincount(idx,weights=v)/np.bincount(idx) for v in y.T],axis=1)
    return grid, values


def project(g,tcp,w):
    n = np.asarray(g["n_A_to_B"])
    offset = tcp[:,:3]-np.asarray(g["center_mm"])/1000
    er = offset - np.outer(offset@n,n)
    er /= np.linalg.norm(er,axis=1)[:,None]
    f = w[:,:3]
    return np.column_stack(((np.cross(n,er)*f).sum(1), (er*f).sum(1), f@n,
                            (w[:,3:]+np.cross(offset,f))@n))


def stats(y):
    res = {}
    for name, v in zip((*CHANNELS,"F_N","M_Nm"),
                       (*y.T,np.linalg.norm(y[:,:3],axis=1),np.linalg.norm(y[:,3:],axis=1))):
        res[name] = dict(mean=float(v.mean()),std=float(v.std()),rms=float(np.sqrt(np.mean(v*v))),
                         p95_abs=float(np.percentile(abs(v),95)),peak_abs=float(max(abs(v))))
    return res


def pair(runs):
    refs, loads = [], []
    for r in runs:
        p = r.background
        if not p:
            continue
        entry = r.report["background"] = {"role":"unmatched", "message":p.get("error","")}
        if "key" in p:
            entry["conditions"] = p["key"]
            (refs if kind(r.report) == FREE else loads).append(r)
    # First compatible selected free run is the reference. Later runs are held out.
    accepted = []
    for r in refs + loads:
        if not r.background or "key" not in r.background:
            continue
        entry = r.report["background"]
        key = entry["conditions"]
        x,y = curve(r)
        if any(r.report["sha256"] == other.report["sha256"] or
               (np.array_equal(x,curve(other)[0]) and np.array_equal(y,curve(other)[1]))
               for other in accepted):
            entry["message"] = "重复记录，不能用于独立对照"
            continue
        reasons = set()
        for ref in refs:
            if ref is not r and ref.report["background"]["role"] != "reference":
                continue
            problem = mismatch(key,ref.background["key"])
            if problem:
                if key["direction"] == ref.background["key"]["direction"]:
                    reasons.add(problem)
                continue
            grid, values = model(ref)
            valid = (x >= grid[0]) & (x <= grid[-1])
            if valid.mean() < .95 or abs(x[-1]-grid[-1]) > .5:
                reasons.add("角度覆盖不一致")
                continue
            if r is ref:
                entry.update(role="reference",message="动态空载基准。可另选同条件空载做独立验证。")
                break
            bg = np.column_stack([np.interp(x[valid],grid,v) for v in values.T])
            residual = y[valid]-bg
            rows = np.flatnonzero(r.rotation)[valid]
            def put(prefix, names, mat):
                for name,col in zip(names,mat.T):
                    data = np.full(len(r.rotation),np.nan)
                    data[rows] = col
                    r.data[prefix+name] = data
            put("bg_", CHANNELS,bg)
            put("comp_", CHANNELS,residual)
            if r.report["geometry"]:
                put("comp_", PROJECTED,project(r.report["geometry"],r.background["tcp"][valid],residual))
            check = kind(r.report) == FREE
            title = "空载验证" if check else "接触估计"
            before, after = stats(y[valid]), stats(residual)
            msg = (f'{title} · 基准 {ref.path.parent.name} · 合力 RMS '
                   f'{before["F_N"]["rms"]:.3f} → {after["F_N"]["rms"]:.3f} N · 合力矩 RMS '
                   f'{before["M_Nm"]["rms"]:.4f} → {after["M_Nm"]["rms"]:.4f} N·m')
            if check and after["F_N"]["rms"] >= before["F_N"]["rms"]:
                msg += "，空载合力未改善，请核实重复性"
            entry.update(role="validation" if check else "contact",message=msg,
                         reference=str(ref.path),reference_sha256=ref.report["sha256"],
                         aligned_samples=len(rows),coverage=float(valid.mean()),before=before,after=after)
            break
        else:
            entry["message"] = "未配对，请勾选同条件动态空载" + ("（"+"、".join(sorted(reasons))+"）" if reasons else "")
        if entry["role"] in ("reference","validation"):
            accepted.append(r)
        if entry["role"]=="reference" and reasons:
            entry["message"] += " 与前组分开："+"、".join(sorted(reasons))+"。"
        if not key["zeroed"]:
            entry["message"] += "；未清零，请核实共用零点"


def repeatability(runs):
    """Independent free runs against a fixed baseline. No fitting to the validation runs."""
    for ref in runs:
        entry = ref.report.get("background", {})
        if entry.get("role") != "reference":
            continue
        tests = [r for r in runs if r.report.get("background",{}).get("role") == "validation"
                 and r.report["background"]["reference"] == str(ref.path)]
        group = [ref, *tests]
        if not tests:
            entry["message"] += " 当前没有可比的独立空载。"
            continue
        grids = [model(r) for r in group]
        lo,hi = max(x[0] for x,_ in grids), min(x[-1] for x,_ in grids)
        if hi <= lo:
            continue
        grid = np.linspace(lo,hi,201)
        mat = np.stack([np.column_stack([np.interp(grid,x,v) for v in y.T]) for x,y in grids])
        # Vector dispersion about the ensemble mean at each angle, equal weight per trial.
        sd = mat.std(axis=0,ddof=1)
        summary = dict(count=len(group), reference=str(ref.path), trials=[str(r.path) for r in group],
                       common_degrees=[float(lo),float(hi)], grid_points=len(grid))
        for label,sl in (("F_N",slice(0,3)),("M_Nm",slice(3,6))):
            spread = np.linalg.norm(sd[:,sl],axis=1)
            summary[label] = dict(spread_rms=float(np.sqrt(np.mean(spread**2))),
                                  peak_spread=float(spread.max()),peak_deg=float(grid[spread.argmax()]))
            for r in tests:
                e = r.report["background"]
                before,after = e["before"][label]["rms"],e["after"][label]["rms"]
                e.setdefault("validation_gain_pct",{})[label] = 100*(1-after/before) if before>1e-12 else None
        for r in group:
            r.report["background"]["repeatability"] = summary
        entry["message"] = (f'同条件空载 {len(group)} 组，首组为基准。等角度离散度 RMS '
                            f'{summary["F_N"]["spread_rms"]:.3f} N / {summary["M_Nm"]["spread_rms"]:.4f} N·m。')
        for r in tests:
            e = r.report["background"]
            gain = e["validation_gain_pct"]
            def fmt(g):
                return "基准值近零" if g is None else f"{g:+.1f}%"
            e["message"] += f'。合力 / 合力矩 RMS 降幅 {fmt(gain["F_N"])} / {fmt(gain["M_Nm"])}。'
    for r in runs:
        e = r.report.get("background",{})
        if e.get("role") == "contact":
            ref = next(s for s in runs if str(s.path) == e["reference"])
            rep = ref.report["background"].get("repeatability")
            e["message"] += (f'。同条件空载共 {rep["count"]} 组，另见空载验证。' if rep
                             else "。暂无独立空载验证，接触残差仅供估计。")


def export(folder,runs,save_rows):
    summary = []
    checks = []
    model_number = 0
    for r in runs:
        e = r.report.get("background")
        if not e:
            continue
        if e["role"] == "reference":
            x,y = model(r)
            model_number += 1
            file = folder/f"background_{model_number:02d}.json"
            software = None
            if "corrected" in r.background:
                software = model(r, r.background["corrected"][r.rotation])[1].tolist()
            file.write_text(json.dumps(dict(schema="directional_background_v2.8",
                software_zero=r.report.get("software_zero"),software_wrench=software,
                original_type=r.report.get("original_type",kind(r.report)),
                manual=bool(r.report.get("type_override")),frame="base axes, moments assumed at TCP",
                interpolation="linear on commanded rotation progress, no extrapolation",
                source=str(r.path),sha256=r.report["sha256"],
                conditions=e["conditions"], settings=r.report["settings"], channels=CHANNELS,
                progress_deg=x.tolist(),wrench=y.tolist()),ensure_ascii=False,allow_nan=False,indent=2),encoding="utf8")
        if e["role"] == "validation":
            for name in ("F_N","M_Nm"):
                group = e["repeatability"]
                checks.append(dict(direction=r.report["direction"],reference=e["reference"],trial=str(r.path),
                    count=group["count"],channel=name,coverage=e["coverage"],**group[name],
                    before_rms=e["before"][name]["rms"],after_rms=e["after"][name]["rms"],
                    reduction_pct=e["validation_gain_pct"][name],residual_p95=e["after"][name]["p95_abs"],
                    residual_peak=e["after"][name]["peak_abs"]))
        for k in e.get("before", {"":{}}):
            row = dict(trial=r.path.parent.name,direction=r.report["direction"],role=e["role"],
                       original_type=r.report.get("original_type",kind(r.report)),effective_type=kind(r.report),
                       manual=r.report.get("type_override",False),
                       reference=e.get("reference",""),message=e["message"],channel=k,
                       samples=e.get("aligned_samples",""),coverage=e.get("coverage",""))
            for side in ("before","after"):
                for field in ("mean","std","rms","p95_abs","peak_abs"):
                    row[side+"_"+field] = e.get(side,{}).get(k,{}).get(field,"")
            summary.append(row)
    if checks:
        save_rows(folder/"free_validation.csv",checks)
    if summary:
        save_rows(folder/"background_summary.csv",summary)
