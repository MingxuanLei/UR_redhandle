"""V2.7 figures shared by the Qt canvas and offline reports."""
import numpy as np
from matplotlib.figure import Figure
from handle_force_diagnostics import JOINTS
from matplotlib.backends.backend_agg import FigureCanvasAgg
from handle_charts import style, COLORS, BLUE, ORANGE, RED, TEAL

BASIC = dict(phase_analysis="操作阶段", wrench_overview="原始六维力",
             filter_comparison="滤波与基线", data_quality="采样质量",
             force_sources="TCP 与法兰对比", flange="法兰原始六维力",
             joints="关节电流与力矩", spikes="异常尖峰分析（8 N）",
             adaptive="尖峰处理对比", concurrence="多源突变对照",
             periodicity="尖峰时间分布", bias_check="法兰偏置与一致性")
MODEL = dict(force_projection="切向 / 径向 / 轴向", force_angle="力与机构角度",
             hinge_torque="铰轴等效力矩", tracking_error="轨迹与时间匹配")
COMPARE = "direction_comparison"
POSES = "static_comparison"
STABILITY = "static_stability"
BIAS = "static_channels"
GRAY = "#8496a6"


def views(run, runs):
    items = BASIC.copy()
    valid = run.report["multi"]["valid"]
    if not valid["wrench_raw"]:
        items.pop("flange")
        items.pop("bias_check")
        items.pop("concurrence")
        items.pop("force_sources")
    if not any(valid[k] for k in JOINTS):
        items.pop("joints")
    if run.report.get("static"):
        items = {BIAS:"静止六通道", STABILITY:"静止程度", **items}
    if run.report["geometry"]:
        items.update(MODEL)
    count = sum(bool(r.report.get("static")) for r in runs)
    if count > 1:
        items[POSES] = "不同姿态对比"
    if len(runs) - count > 1:
        items[COMPARE] = "多组实验对比"
    return items


def draw(fig, key, run, runs, phase=None):
    fig.clear()
    if key == COMPARE:
        run = next(r for r in runs if not r.report.get("static"))
    d = run.data
    rot = run.rotation
    g = run.report["geometry"]
    s = run.report["settings"]
    mask = np.ones(len(rot), bool) if phase is None else d["phase"] == phase
    t = d["t_s"][mask]
    note = ("三点中值  " if s["median3"] else "") + (
        f'{s["zero_phase_lowpass_Hz"]:g} Hz 低通  ' if s["zero_phase_lowpass_Hz"] else "")
    note += "相对阶段 1" if s["relative"] else "未减基线"
    if s["repair"]:
        note = "孤点插值  " + note
    if key in ("adaptive", "concurrence", "periodicity"):
        note = f'MAD × {s["factor"]:g}   ' + (note if key == "adaptive" else "原始值")
    if key == "bias_check":
        note = run.report["adaptive"]["flange"]["status"]
    title = views(run, runs)[key]
    if key == POSES:
        compare_static(fig, runs)
        return
    if key == STABILITY:
        note = "实际反馈"
    if key == COMPARE:
        fig.suptitle(f"{title}   ·   {note}", fontsize=11)
    else:
        fig.suptitle(f"{title}   |   {run.label}   ·   "+("原始值" if key in ("wrench_overview","data_quality","force_sources","flange","joints","spikes") else note),
                     fontsize=10)

    def stack(units, xlabel="机器人相对时间 (s)", shared=True):
        axs = fig.subplots(len(units), 1, sharex=shared, squeeze=False)[:, 0]
        for ax, unit in zip(axs, units):
            ax.set_ylabel(unit)
            ax.grid(True, lw=.65)
            ax.margins(x=.01, y=.13)
        axs[-1].set_xlabel(xlabel)
        return axs

    def line(ax, x, y, name, color, width=1.25):
        ax.plot(x, y, label=name, color=color, lw=width,
                marker="." if len(x) < 3 else None)

    if key == COMPARE:
        runs = [r for r in runs if not r.report.get("static")]
        angular = all(r.report["geometry"] for r in runs)
        units = ["合力 (N)", "合力矩 (N·m)"]
        if angular:
            units.append("等效力矩 (N·m)")
        axs = stack(units, "TCP 估算角度 (°)    A 位为 0°" if angular else "机器人相对时间 (s)")
        for i, other in enumerate(runs):
            z = other.data
            sel = other.rotation if angular else slice(None)
            x = z["angle_deg" if angular else "t_s"][sel]
            for ax, name in zip(axs, ("F_N","M_Nm","tau_Nm")):
                line(ax, x, z[name][sel], other.label, COLORS[i % len(COLORS)])
        axs[0].legend(fontsize=8, ncol=2)
    elif key == STABILITY:
        axs = stack(["关节速度峰值 (rad/s)", "位置偏差 (mm)", "姿态偏差 (°)"])
        limits = run.report["static"]["pose"]["limits"]
        for ax, col, limit in zip(axs, ("max_abs_qd_rad_s", "position_delta_mm", "orientation_delta_deg"),
                                  ("qd_rad_s","position_mm","angle_deg")):
            line(ax, t, d[col], "反馈", BLUE)
            ax.axhline(limits[limit], color=ORANGE, ls="--", lw=1, label="复核参考线")
        axs[0].legend(ncol=2)
    elif key == BIAS:
        axs = fig.subplots(3, 2, sharex=True)
        for ax, ch in zip(axs.T.flat, run.report["static"]["channels"]):
            name = ch["channel"]
            ax.set_ylabel(name.replace("_", " / ").replace("Nm","N·m"))
            ax.grid(True, lw=.6)
            line(ax,t,d["raw_"+name],"原始",GRAY,.7)
            line(ax,t,d[name],"处理后",BLUE,1.1)
            ax.axhline(ch["raw_median"], color=ORANGE, ls="--", lw=1,label="原始中位数")
            ax.margins(x=.01)
        for ax in axs[-1]:
            ax.set_xlabel("机器人相对时间 (s)")
        axs[0,0].legend(ncol=3,fontsize=7)
    elif key == "force_sources":
        axs = stack(["合力 (N)", "合力矩 (N·m)"])
        for ax, name in zip(axs, ("F_N", "M_Nm")):
            line(ax, t, d["raw_"+name][mask], "TCP", BLUE, 1)
            line(ax, t, d["flange_"+name][mask], "法兰", ORANGE, 1)
            ax.legend(ncol=2)
    elif key == "joints":
        groups = [(k, label) for k,label in zip(JOINTS, ("电流 (A)", "目标 (N·m)", "补偿 (N·m)"))
                  if run.report["multi"]["valid"][k]]
        axs = stack([label for k,label in groups])
        for ax,(k,_) in zip(axs,groups):
            for j,color in enumerate(COLORS, 1):
                y = d[f"{k}_{j}"][mask]
                if k=="joint_torque":
                    y = np.where(d["torque_initial_zero"][mask], np.nan, y)
                ax.plot(t, y, "." if k=="joint_torque" or len(t)<3 else "-",
                        label=f"J{j}", color=color, lw=.9, ms=3)
        axs[0].legend(ncol=6, fontsize=8)
    elif key == "adaptive":
        axs = stack(["合力 (N)", "合力矩 (N·m)", "偏离 / 阈值"])
        for ax, name in zip(axs, ("F_N","M_Nm")):
            for prefix,label,color,lw in (("raw_","原始",GRAY,.9),("repaired_","插值步骤后",BLUE,.85),
                                           ("","最终",TEAL,1.4)):
                if prefix=="repaired_" and not s["repair"]:
                    continue
                line(ax,t,d[prefix+name][mask],label,color,lw)
        axs[0].legend(ncol=3,fontsize=8)
        scores = []
        for k,label,color in (("force","力",BLUE),("moment","力矩",TEAL)):
            scores.append(d[k+"_dev"][mask]/d[k+"_limit"][mask])
            line(axs[2],t,scores[-1],label,color,.8)
        score = np.maximum(*scores)
        axs[2].axhline(1,color=GRAY,ls="--",lw=.9)
        changed = d["repaired_flag"][mask].astype(bool)
        kept = d["adaptive_flag"][mask].astype(bool) & ~changed
        for idx,marker,color,action in ((changed,"o",RED,"已插值"), (kept,"x",ORANGE,"保留")):
            axs[2].scatter(t[idx],score[idx],marker=marker,c=color,s=14,zorder=3,label=f"{action} {idx.sum()}")
        axs[2].legend(ncol=4,fontsize=8)
    elif key == "concurrence":
        groups = [("force","flange_force","力"),("moment","flange_moment","力矩")]
        if any(np.isfinite(d[k+"_dev"]).any() for k in ("current","target")):
            groups.append(("current","target","关节"))
        axs = stack([unit+" / 阈值" for _,_,unit in groups])
        for ax,(k1,k2,unit) in zip(axs,groups):
            labels = ("电流","目标力矩") if unit=="关节" else ("TCP","法兰")
            for k,label,color in zip((k1,k2),labels,(BLUE,ORANGE)):
                if np.isfinite(d[k+"_dev"]).any():
                    line(ax,t,d[k+"_dev"][mask]/d[k+"_limit"][mask],label,color,.9)
            ax.axhline(1,color=GRAY,ls="--",lw=.9)
            ax.legend(ncol=2,fontsize=8)
    elif key == "periodicity":
        axs = stack(["候选间隔 (s)","控制器相位 (ms)"])
        idx = d["adaptive_flag"][mask].astype(bool)
        intervals = d["event_interval_s"][mask]
        axs[0].scatter(t[idx],intervals[idx],s=12,color=BLUE)
        axs[0].axhline(.82,ls="--",color=ORANGE,label="0.82 s 参考线")
        axs[0].legend(fontsize=8)
        phase_ms = d["modulo_ms"][mask]
        axs[1].scatter(t, phase_ms, s=3, color=GRAY, alpha=.28, label="全部帧")
        axs[1].scatter(t[idx],phase_ms[idx],s=13,color=RED,label=f"候选 {idx.sum()} 帧")
        axs[1].set_ylim(-3,106)
        axs[1].legend(ncol=2,fontsize=8)
    elif key == "bias_check":
        fit = run.report["adaptive"]["flange"]
        units = ["力偏移 (N)", "力矩偏移 (N·m)"]
        if "flange_residual_N" in d:
            units.append("残差 (N)")
        axs = stack(units)
        for ax,k,color in zip(axs,("flange_center_F_N","flange_center_M_Nm"),(BLUE,TEAL)):
            line(ax,t,d[k][mask],"法兰各分量减全程中位数后取模",color,1)
            ax.legend(fontsize=8)
        if len(axs)==3:
            line(axs[2],t,d["flange_residual_N"][mask],
                 f'同组拟合   k = {fit["k_N"]:.4f} N   RMS = {fit["rms_N"]:.2g} N',ORANGE,.8)
            axs[2].legend(fontsize=8)
    elif key == "spikes":
        groups = [(k,label) for k,label in (("current_jump_A","电流突变 (A)"),
                  ("target_jump_Nm","目标突变 (N·m)")) if k in d]
        axs = stack(["合力 (N)", "力突变 (N)"] + [label for _,label in groups])
        single = d["spike_8N"][mask].astype(bool)
        uncertain = d["uncertain_8N"][mask].astype(bool)
        y = d["raw_F_N"][mask]
        line(axs[0], t, y, "TCP", BLUE, .9)
        axs[0].axhline(8, color=GRAY, ls="--", lw=.8, label="8 N")
        axs[0].scatter(t[single], y[single], c=RED, s=15, label=f"单帧 {single.sum()}", zorder=3)
        axs[0].scatter(t[uncertain], y[uncertain], c=ORANGE, marker="x", label=f"待复核 {uncertain.sum()}")
        axs[0].legend(ncol=4, fontsize=8)
        line(axs[1], t, d["TCP_jump_N"][mask], "TCP", BLUE, .85)
        if "flange_jump_N" in d:
            line(axs[1], t, d["flange_jump_N"][mask], "法兰", ORANGE, .85)
        axs[1].legend(ncol=2, fontsize=8)
        for ax,(k,label) in zip(axs[2:],groups):
            y = d[k][mask]
            line(ax, t, y, label, TEAL, .8)
            ax.scatter(t[single], y[single], c=RED, s=10, zorder=3)
    elif key in ("wrench_overview","flange"):
        prefix = "flange_" if key == "flange" else "raw_"
        axs = stack(["力 (N)", "力矩 (N·m)"])
        for ax, names, unit in zip(axs, ("F","M"), ("N","Nm")):
            for xyz, color in zip("xyz", COLORS):
                name = names + xyz
                line(ax, t, d[prefix+name+"_"+unit][mask], name, color, 1)
            ax.legend(ncol=3)
    elif key in ("phase_analysis","filter_comparison"):
        opening = key == "phase_analysis" and "opening" in d and np.isfinite(d["opening"][mask]).any()
        axs = stack(["合力 (N)", "合力矩 (N·m)"] + (["夹爪开度"] if opening else []))
        for ax, name in zip(axs, ("F_N","M_Nm")):
            line(ax, t, d["raw_"+name][mask], "原始", GRAY, .85)
            line(ax, t, d[name][mask], "处理后", BLUE, 1.35)
        if opening:
            line(axs[2], t, d["opening"][mask], "实际", TEAL)
            if "opening_target" in d:
                axs[2].plot(t, d["opening_target"][mask], "--", label="目标", lw=1, color=ORANGE)
            axs[2].legend(ncol=2)
        axs[0].legend(ncol=2)
        if key == "phase_analysis":
            for row in run.stats[1:]:
                if phase is not None and row["phase"] != phase:
                    continue
                left, right = row["start_s"], row["end_s"]
                for ax in axs:
                    ax.axvspan(left, right, color=COLORS[row["phase"] % 6], alpha=.09, lw=0)
                if right-left > .095*np.ptp(t):
                    axs[0].text((left+right)/2, .06, row["stage"], transform=axs[0].get_xaxis_transform(),
                                fontsize=8, ha="center", color="#324860")
    elif key == "data_quality":
        axs = stack(["间隔 (ms)", "合力 (N)", "合力 (N)"], "机器人时间戳对 102.4 ms 取余 (ms)", False)
        axs[0].plot(t[1:], np.round(np.diff(t)*1000, 5), color=BLUE)
        axs[0].set_xlabel("机器人相对时间 (s)")
        f = d["raw_F_N"][mask]
        high = f > 8
        line(axs[1], t, f, "原始合力", GRAY, .8)
        axs[1].scatter(t[high], f[high], s=10, color=RED, label=f"超过 8 N 共 {high.sum()} 点（仅标记）")
        axs[1].set_xlabel("机器人相对时间 (s)")
        axs[1].legend(ncol=2)
        x = (np.rint(d["robot_s"][mask]*10000) % 1024) / 10
        axs[2].scatter(x, f, c=np.where(high, RED, BLUE), s=6)
        axs[2].axvspan(71.6,75.6, color=ORANGE, alpha=.14, label="历史观察窗口 71.6–75.6 ms")
        axs[2].legend()
    elif key == "tracking_error":
        axs = stack(["位置差 (mm)", "约束差 (mm)"], "旋转段相对时间 (s)")
        x = d["t_s"][rot]
        x = x-x[0]
        line(axs[0], x, d["error_mm"][rot], "同一行", GRAY)
        if "aligned_mm" in d:
            line(axs[0], x, d["aligned_mm"][rot], f'参考回移 {g["best_shift_ms"]} ms 后', BLUE)
        line(axs[1], x, d["radial_mm"][rot], "径向", TEAL)
        line(axs[1], x, d["axial_mm"][rot], "轴向", ORANGE)
        for ax in axs:
            ax.legend(ncol=2)
    else:
        angular = key != "force_projection"
        x = d["angle_deg"][rot] if angular else d["t_s"][rot]
        if not angular:
            x = x-x[0]
        label = "TCP 估算角度 (°)    A 位为 0°" if angular else "旋转段相对时间 (s)"
        if key == "hinge_torque":
            axs = stack(["铰轴等效 (N·m)", "腕部合力矩 (N·m)"], label)
            names = ("tau_Nm","M_Nm")
        else:
            axs = stack(["切向 Ft (N)", "径向 Fr (N)", "轴向 Fa (N)"], label)
            names = ("Ft_N","Fr_N","Fa_N")
        for ax, name, color in zip(axs, names, COLORS):
            line(ax, x, d["raw_"+name][rot], "原始", GRAY, .8)
            line(ax, x, d[name][rot], "处理后", color, 1.5)
        axs[0].legend(ncol=2)


def compare_static(fig, runs):
    from handle_force_analysis import pose_table
    rows = pose_table(runs)
    x = np.arange(len(rows))
    labels = []
    fig.suptitle("不同姿态对比   |   原始中位数 ± 标准差    ·    * 需复核", fontsize=10)
    for j, row in enumerate(rows):
        name = str(row["name"])
        if len(name)>9 or len(rows)>12:
            name = name[:6]
        gap = "—" if row["opening"] is None else f'{row["opening"]:.3f}'
        flag = "*" if row["review"] != "未触发提示" else ""
        labels.append(f'{j+1} {name}{flag}\n{row["delta_to_first_deg"]:.1f}° / {gap}')
    axs = fig.subplots(2, 1, sharex=True)
    for ax, prefix, unit, title in zip(axs, "FM", ("N","Nm"), ("力 (N)", "力矩 (N·m)")):
        ax.axhline(0, color=GRAY, lw=.8)
        for k, xyz in enumerate("xyz"):
            name = prefix + xyz
            key = name+"_"+unit+"_raw_"
            y = [row[key+"median"] for row in rows]
            sd = [row[key+"std"] for row in rows]
            ax.errorbar(x+(k-1)*.2, y, yerr=sd, fmt="o", ms=4, capsize=3,
                        color=COLORS[k], label=name)
        ax.set_ylabel(title)
        ax.grid(axis="y")
        ax.legend(ncol=3)
        ax.set_xlim(-.55,len(rows)-.45)
    skip = max(1, int(np.ceil(len(rows)/8)))
    axs[1].set_xticks(x[::skip],labels[::skip],fontsize=8)
    axs[1].set_xlabel("实验序号与名称   ·   相对首组的姿态角差 / 夹爪开度")


def save_charts(folder, runs):
    with style():
        keys = views(runs[0], runs)
        for key in keys:
            if len(runs)>1 and key not in (COMPARE, POSES):
                continue
            fig = Figure(figsize=(10.5, 6), layout="constrained")
            FigureCanvasAgg(fig)
            draw(fig, key, runs[0], runs)
            fig.savefig(folder/(key+".png"), dpi=180)
            fig.clear()
