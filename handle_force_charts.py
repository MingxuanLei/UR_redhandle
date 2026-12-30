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
    if "comp_Fx_N" in run.data:
        items["background"] = "动态空载与六维力补偿"
        if "comp_Ft_N" in run.data:
            items["background_projection"] = "补偿后机构力与力矩"
    if references(runs):
        items["directional_models"] = "方向背景模型"
    if "soft_comp_Fx_N" in run.data:
        items["software_zero"] = "软件零偏校正对比"
    if "operation" in run.report:
        items["operation_states"] = "操作状态识别"
    if run.report.get("background",{}).get("repeatability"):
        items["free_validation"] = "空载重复性与补偿验证"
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
    if key == "directional_models":
        return draw_models(fig,references(runs))
    if key == "software_zero":
        return draw_zero(fig,run)
    if key == "operation_states":
        return draw_operation(fig,run)
    if key == "free_validation":
        draw_validation(fig,run,runs)
        return
    if key in ("background", "background_projection"):
        draw_background(fig,run,key == "background_projection")
        return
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


def draw_background(fig,run,projected):
    from handle_dynamic_background import CHANNELS, PROJECTED
    d, summary = run.data, run.report["background"]
    x = d["progress_deg"][run.rotation]
    validation = summary["role"] == "validation"
    fig.suptitle(("独立空载验证" if validation else "接触力估计") + "   |   "+run.label,fontsize=10)
    axes = fig.subplots(2 if projected else 3,2,sharex=True,squeeze=False)
    keys = PROJECTED if projected else [CHANNELS[i] for i in (0,3,1,4,2,5)]
    for ax,k in zip(axes.flat,keys):
        y = d[k][run.rotation]
        out = d["comp_"+k][run.rotation]
        ax.plot(x,y,color=BLUE,lw=1,label="处理后实测")
        ax.plot(x,y-out if projected else d["bg_"+k][run.rotation],color=ORANGE,lw=1,label="动态空载")
        ax.plot(x,out,color=TEAL,lw=1.35,label="空载残差" if validation else "补偿后")
        ax.set_ylabel(k.split("_")[0]+" ("+("N·m" if k.endswith("Nm") else "N")+")")
        ax.grid(alpha=.2)
    axes[0,0].legend(ncol=3,fontsize=8)
    fig.supxlabel("从本方向起点计的参考进度 (°)",fontsize=10)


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


def draw_validation(fig,run,runs):
    from handle_dynamic_background import CHANNELS, curve
    info = run.report["background"]["repeatability"]
    group = {str(r.path):r for r in runs}
    axes = fig.subplots(2,2,sharex=True)
    for index,path in enumerate(info["trials"]):
        r = group[path]
        x,original = curve(r)
        residual = None if not index else np.column_stack([r.data["comp_"+k][r.rotation] for k in CHANNELS])
        for j,sl in enumerate((slice(0,3),slice(3,6))):
            for col,w in enumerate((original,residual)):
                if w is not None:
                    axes[j,col].plot(x,np.linalg.norm(w[:,sl],axis=1),
                                     color=COLORS[index%len(COLORS)],lw=1.2,
                                     label="基准" if not index else f"验证 {index}")
    for j,unit in enumerate(("合力 (N)","合力矩 (N·m)")):
        for ax in axes[j]:
            ax.grid(alpha=.25)
            ax.set_ylabel(unit)
            ax.set_ylim(bottom=0)
    for ax,title in zip(axes[0],("实测","补偿残差")):
        ax.set_title(title)
        ax.legend(fontsize=8,ncol=2)
    for ax in axes[1]:
        ax.set_xlabel("参考旋转进度 (°)")
    fig.suptitle(f'空载重复性 · {info["count"]} 组 · {run.report["direction"]}')



def draw_models(fig, refs):
    from handle_dynamic_background import model, CHANNELS
    axes = fig.subplots(3, 2, sharex=True)
    for i, ref in enumerate(refs):
        x, y = model(ref)
        direction = ref.report["direction"].replace("_to_", " → ")
        for j, ax in enumerate(axes.T.flat):
            ax.plot(x,y[:,j],label=f"{i+1}  {direction}",color=COLORS[i%len(COLORS)],lw=1.35)
            ax.set_ylabel(CHANNELS[j].replace("_"," / "))
    axes[0,0].legend(fontsize=8,ncol=2)
    for ax in axes[-1]:
        ax.set_xlabel("各自起点的指令转角 (°)")
    fig.suptitle("动态空载背景模型  ·  基系六通道，按任务和方向独立建模")


def draw_zero(fig, run):
    from handle_force_operation import matrix
    axes = fig.subplots(2,2,gridspec_kw={"width_ratios":[1.55,1]})
    x = run.data["progress_deg"]
    rows = run.report["compensation_rms"]
    pos = np.arange(len(rows))
    labels = {"rotation":"旋转","approach":"接近","retreat":"撤离"}
    for i, (unit,key) in enumerate((("合力 (N)","F_N"),("合力矩 (N·m)","M_Nm"))):
        ax, bar = axes[i]
        for j,(prefix,method,name,color) in enumerate((
                ("","filtered","滤波原值",GRAY),("comp_","direct","直接补偿",BLUE),
                ("soft_comp_","software","软件校正后补偿",ORANGE))):
            values = matrix(run,prefix)[:,3*i:3*i+3]
            ax.plot(x,np.linalg.norm(values,axis=1),color=color,label=name,lw=1.4)
            bar.bar(pos+.25*(j-1),[m[method][key] for m in rows],width=.24,color=color)
        ax.set_ylabel(unit)
        bar.set_xticks(pos,[labels[m["window"]] for m in rows])
    axes[0,0].legend(fontsize=8,ncol=3)
    axes[0,1].set_title("各窗口 RMS")
    axes[1,0].set_xlabel("旋转指令进度 (°)")
    axes[1,1].set_xlabel("接近、撤离为张爪对照窗口")
    fig.suptitle(run.report["direction"].replace("_to_"," → ")+"    软件零偏对比  ·  撤离末段估计，仅离线")


def draw_operation(fig, run):
    from handle_force_operation import STATES
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    d, op = run.data, run.report["operation"]
    ids = np.isfinite(d["operation_code"])
    x = d["progress_deg"][ids]
    code = d["operation_code"][ids].astype(int)
    a,b,c = fig.subplots(3,1,sharex=True,gridspec_kw={"height_ratios":[3,2,.45]})
    for label, channel, color in zip(("切向","径向","轴向"),("Ft_N","Fr_N","Fa_N"),COLORS):
        a.plot(x,d["comp_"+channel][ids],label=label,color=color)
    a.set_ylabel("补偿力 (N)")
    a.legend(ncol=3,fontsize=8)
    b.plot(x,d["comp_tau_Nm"][ids],color=RED)
    b.set_ylabel("铰轴力矩 (N·m)")
    for ax in (a,b):
        ax.axhline(0,color=GRAY,lw=.6)
        ax.axvline(op["peak_at_deg"],color=RED,ls="--",lw=1)
    colors = ["#c5dae7","#dddddd",ORANGE,TEAL,RED]
    edges = np.r_[x[0],(x[1:]+x[:-1])/2,x[-1]]
    c.pcolormesh(edges,[0,1],code[None,:],cmap=ListedColormap(colors),vmin=0,vmax=4)
    c.set_yticks([])
    c.set_xlim(x[0],x[-1])
    c.set_xlabel("旋转指令进度 (°)")
    c.legend(handles=[Patch(color=color,label=label) for color,label in zip(colors,STATES)],
             loc="upper center",bbox_to_anchor=(.5,-1.75),ncol=5,fontsize=8)
    fig.suptitle(run.report["direction"].replace("_to_"," → ")+
                 f"    旋转载荷状态  ·  铰轴力矩绝对峰值处 {op['peak_at_deg']:.2f}°，{op['tau_Nm']:+.4f} N·m")


def references(runs):
    return [r for r in runs if r.report.get("background",{}).get("role") == "reference"]


def save_charts(folder, runs):
    with style():
        keys = views(runs[0], runs)
        for key in keys:
            if key=="free_validation":
                continue
            if len(runs)>1 and key not in (COMPARE, POSES, "directional_models"):
                continue
            fig = Figure(figsize=(10.5, 6), layout="constrained")
            FigureCanvasAgg(fig)
            draw(fig, key, runs[0], runs)
            fig.savefig(folder/(key+".png"), dpi=180)
            fig.clear()
        for i,r in enumerate(runs,1):
            entry = r.report.get("background",{})
            if entry.get("role")=="reference" and entry.get("repeatability") and len(runs)>1:
                fig = Figure(figsize=(11,6),layout="constrained")
                FigureCanvasAgg(fig)
                draw_validation(fig,r,runs)
                fig.savefig(folder/f"free_validation_{i:02d}.png",dpi=180)
                fig.clear()
