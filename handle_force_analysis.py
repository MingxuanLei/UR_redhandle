"""V2.7 read-only trial analysis. No robot or control interfaces."""
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import csv
import hashlib
import json

import numpy as np

from handle_force_filter import process
import handle_force_diagnostics as diagnostics
import handle_force_spikes as spikes
import handle_dynamic_background as dynamic
import handle_force_operation as operation
from handle_force_geometry import ROOT, geometry
from handle_static import MODE, static_summary, angle_difference

TRIALS = ROOT / "handle_trials"
OUTPUT = ROOT / "force_analysis_results"
PHASES = {-2: "原地张开", -1: "移入", 0: "接近夹持", 1: "夹持复核",
          2: "旋转", 3: "终点保持", 4: "松爪", 5: "撤离", 9: "未分段"}
COMPONENTS = ("Fx_N", "Fy_N", "Fz_N", "Mx_Nm", "My_Nm", "Mz_Nm")


def read_json(path):
    return path.read_text(encoding="utf-8-sig")


def direction(meta):
    if meta.get("mode") == MODE:
        return "静止空载"
    name = {"A_to_B": "A → B", "B_to_A": "B → A"}.get(meta.get("direction"), "未标方向")
    return (dynamic.label(meta)+" "+name).strip()


@dataclass
class Trial:
    path: Path
    data: dict
    stats: list
    report: dict
    background: dict | None = None

    @property
    def label(self):
        if self.report.get("static"):
            return "静止  " + self.path.parent.name.removeprefix("static_")
        return direction(self.report) + "  " + self.path.parent.name

    @property
    def rotation(self):
        return self.data["phase"] == 2


def metrics(t, w):
    result = {}
    for name, values in (("F", w[:, :3]), ("M", w[:, 3:])):
        v = np.linalg.norm(values, axis=1)
        result.update({name+"_"+k: float(x) for k, x in dict(
            mean=v.mean(), median=np.median(v), rms=np.sqrt(np.mean(v*v)),
            p95=np.percentile(v, 95), peak=v.max(), peak_s=t[v.argmax()]).items()})
    return result


def analyze(path, cutoff=4., median3=True, relative=False, repair=True, factor=6., override=None):
    path = Path(path).resolve()
    if path.is_dir():
        path = path / "trial.npz"
    if path.name != "trial.npz":
        raise ValueError("请选择实验目录内的 trial.npz。")
    notes = []
    side = path.with_suffix(".json")
    meta = json.loads(read_json(side)) if side.exists() else {}
    if not meta:
        notes.append("缺少 trial.json，方向和模型未核实。")
    with np.load(path, allow_pickle=False) as src:
        if "robot_s" not in src or "wrench" not in src:
            raise ValueError("缺少 robot_s 或 wrench。")
        stamp = np.array(src["robot_s"], float)
        raw = np.array(src["wrench"], float)
        if stamp.ndim != 1 or len(stamp) < 2 or raw.shape != (len(stamp), 6) or not np.isfinite(raw).all():
            raise ValueError("至少需要两帧有效数据，wrench 应为 N × 6 且没有缺失值。")
        size = len(stamp)
        if meta.get("samples", size) != size:
            raise ValueError("trial.json 样本数与 NPZ 不一致，请检查是否来自同一次实验。")
        aux = {}
        for k in ("phase", "host_s", "opening", "opening_target", "tcp", "tcp_target", "theta_ref_rad", "qd_rad_s", "reference_s"):
            if k in src:
                a = np.asarray(src[k], float)
                if a.shape != ((size, 6) if k.startswith("tcp") or k == "qd_rad_s" else (size,)):
                    raise ValueError(f"{k} 长度或维度异常。")
                aux[k] = a
        diagnostics.load(src, aux, size, notes)
    t = stamp - stamp[0]
    phase = aux.get("phase", np.full(size, 9))
    if not np.isin(phase, list(PHASES)).all():
        raise ValueError("存在未知的 phase 阶段编号。")
    phase = phase.astype(int)
    labels = dict(PHASES)
    static = meta.get("mode") == MODE
    if static:
        if np.any(phase != 0) or "tcp" not in aux or "qd_rad_s" not in aux:
            raise ValueError("静止记录缺少阶段、TCP 或关节速度。")
        labels[0] = "静止空载"
        relative = False
    if meta.get("mode") == "record":
        labels[0] = "单独采集"
    if "task" not in meta and 1 in phase:
        labels[1] = "稳定参考"
    if not np.isfinite(stamp).all() or np.any(np.diff(stamp)<=0):
        raise ValueError("robot_s 含无效值、重复或倒序，无法建立时间轴。")
    fixed, extra_data, adaptive = spikes.screen(stamp, phase, raw, aux, meta, repair, factor)
    filt, qc, isolated = process(stamp, raw, cutoff, median3, notes, phase=phase, repaired=fixed)
    if adaptive["torque_initial_zero"]:
        notes.append("首笔补偿力矩全零，已标记并从关节图隐藏。")
    host = aux.get("host_s")
    if host is not None:
        qc["host_non_increasing"] = int(np.sum(np.diff(host) <= 0))
    hold = raw[phase == 1]
    baseline = np.median(hold, axis=0) if len(hold) >= 5 else None
    if relative:
        if baseline is None:
            raise ValueError("阶段 1 不足 5 帧，取消“相对夹持基线”后重试。")
        filt -= baseline
    adaptive["filtered_peak_N"] = float(np.linalg.norm(filt[:,:3],axis=1).max())
    data = dict(t_s=t, robot_s=stamp, phase=phase, isolated_8N=isolated.astype(int))
    for k in ("opening", "opening_target"):
        if k in aux:
            data[k] = aux[k]
    data.update(extra_data)
    for prefix, w in (("raw_", raw), ("repaired_", fixed), ("", filt)):
        data.update(zip([prefix+k for k in COMPONENTS], w.T))
        data[prefix+"F_N"] = np.linalg.norm(w[:, :3], axis=1)
        data[prefix+"M_Nm"] = np.linalg.norm(w[:, 3:], axis=1)
    stats = []
    for k in [None, *np.unique(phase).tolist()]:
        mask = phase == k if k is not None else np.ones(size, bool)
        stats.append(dict(phase="all" if k is None else k, stage="全程" if k is None else labels[k],
                          count=int(mask.sum()), start_s=float(t[mask][0]), end_s=float(t[mask][-1]),
                          **{"raw_"+key: x for key, x in metrics(t[mask], raw[mask]).items()},
                          candidates=int(data["adaptive_flag"][mask].sum()),
                          corrected=int(data["repaired_flag"][mask].sum()),
                          **{"repaired_"+key: x for key,x in metrics(t[mask],fixed[mask]).items()},
                          **metrics(t[mask], filt[mask])))
    info = None
    rot = phase == 2
    summary = None
    if static:
        summary, extra = static_summary(meta, t, raw, filt, aux, COMPONENTS, qc)
        data.update(extra)
        notes.extend(summary["issues"])
    elif rot.sum() >= 2 and all(k in aux for k in ("tcp", "tcp_target", "theta_ref_rad")):
        try:
            fields, info = geometry(meta, t[rot], aux["tcp"][rot], aux["tcp_target"][rot],
                                    aux["theta_ref_rad"][rot], raw[rot], filt[rot])
            for k, v in fields.items():
                data[k] = np.full(size, np.nan)
                data[k][rot] = v
        except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
            notes.append(f"无法关联铰轴，仅显示时域数据（{exc}）。")
    else:
        notes.append("缺少旋转段或参考 TCP，已省略机构投影。")
    result = meta.get("result", "未知")
    if "未完成" in result or "失败" in result or "中止" in result:
        notes.append(f"非完整记录，{result}")
    report = dict(schema="force_analysis_v2.8", adaptive=adaptive, source=str(path), static=summary,
                  sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  direction=meta.get("direction"), mode=meta.get("mode"), result=result,
                  samples=size, duration_s=float(t[-1]), quality=qc, geometry=info,
                  settings=dict(repair=repair, factor=factor, median3=median3, zero_phase_lowpass_Hz=cutoff, relative=relative),
                  hold_median=None if baseline is None else baseline.tolist(),
                  interpretation="raw_ 为原值。repaired_ 为插值步骤后、滤波和减基线前的值。F 单位 N，M 单位 N·m。阶段来自程序。"
                  "阶段 1 可能已承载。8 N 仅用于标记。时间匹配仅供离线诊断。",
                  notes=notes, statistics=stats)
    report["multi"] = diagnostics.diagnostics(meta, aux, raw, data, COMPONENTS)
    if meta.get("experiment_type"):
        report["experiment_type"] = meta["experiment_type"]
    if override is not None:
        if not dynamic.kind(meta) or override not in ("contact",dynamic.FREE):
            raise ValueError("仅完整自主任务可指定接触或动态空载")
        report["original_type"] = dynamic.kind(meta)
        report["experiment_type"] = override
        report["type_override"] = True
        # Preserve legacy completion evidence before changing its role.
        meta = dict(meta, experiment_type=override, completed=dynamic.finished(meta))
    background = dynamic.prepare(meta, aux, data, report["settings"])
    if background and "key" in background:
        background["aux"] = aux
    return Trial(path, data, stats, report, background)


def batch(paths, overrides=None, **settings):
    roles = {Path(k).resolve(): v for k,v in (overrides or {}).items()}
    runs, failures = [], []
    for path in paths:
        try:
            p = Path(path).resolve()
            runs.append(analyze(p, override=roles.get(p/'trial.npz' if p.is_dir() else p), **settings))
        except Exception as exc:
            failures.append(f"{Path(path).parent.name} / {Path(path).name}  {exc}")
    if not runs:
        raise ValueError("\n".join(failures) or "请至少勾选一组实验。")
    dynamic.pair(runs)
    dynamic.repeatability(runs)
    operation.analyze(runs)
    return runs, failures


def save_rows(path, rows):
    with path.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pose_table(runs):
    """One row per trial. Relative rotations use the first actual TCP as origin."""
    table = []
    for i, r in enumerate(runs, 1):
        s = r.report.get("static")
        if not s:
            continue
        p = s["pose"]
        if not table:
            first = p["rotvec_rad"]
        item = dict(trial=i, folder=r.path.parent.name, name=s["name"],
                    review="、".join(s["issues"]) or "未触发提示",
                    duration_s=r.report["duration_s"], samples=r.report["samples"],
                    delta_to_first_deg=float(angle_difference(first, p["rotvec_rad"])),
                    reference=s["reference"]["label"] if s["reference"] else "",
                    reference_error_deg=p.get("reference_error_deg"),
                    opening=p["opening_median"], opening_span=p["opening_span"],
                    opening_frames=p["opening_frames"], peak_qd_rad_s=p["peak_qd_rad_s"],
                    peak_position_mm=p["peak_position_mm"], peak_angle_deg=p["peak_angle_deg"],
                    flagged_frames=p["flagged_frames"])
        for axis, x, rx in zip("xyz", p["position_m"], p["rotvec_rad"]):
            item[axis+"_m"] = x
            item["r"+axis+"_rad"] = rx
        for ch in s["channels"]:
            item.update({ch["channel"]+"_"+k: v for k,v in ch.items() if k!="channel"})
        table.append(item)
    return table


def export(runs, root=OUTPUT):
    from handle_force_charts import save_charts
    folder = Path(root) / datetime.now().strftime("analysis_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    dynamic.export(folder, runs, save_rows)
    operation.export(folder, runs, save_rows)
    table = []
    for i, run in enumerate(runs, 1):
        sub = folder / f"{i:02d}_{run.path.parent.name}"
        sub.mkdir()
        save_rows(sub/"statistics.csv", run.stats)
        diagnostics.write_events(sub/"spikes.csv", run.report["multi"])
        spikes.write_events(sub/"adaptive_spikes.csv",run.report["adaptive"])
        if run.report.get("static"):
            save_rows(sub/"static_channels.csv", run.report["static"]["channels"])
        table.extend(dict(trial=sub.name, direction=run.report["direction"], **row) for row in run.stats)
        with (sub/"signals.csv").open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(run.data)
            for row in zip(*run.data.values()):
                writer.writerow([x if np.isfinite(x) else "" for x in row])
        (sub/"analysis.json").write_text(json.dumps(run.report, indent=2, ensure_ascii=False,
                                                     allow_nan=False), encoding="utf-8")
        save_charts(sub, [run])
    save_rows(folder/"statistics.csv", table)
    save_rows(folder/"source_summary.csv", list(diagnostics.source_table(runs)))
    poses = pose_table(runs)
    if poses:
        save_rows(folder/"static_poses.csv", poses)
    if len(runs) > 1:
        save_charts(folder, runs)
    return folder


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="离线分析第五栏的试验记录并另存图表")
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--cutoff", type=float, default=4.)
    parser.add_argument("--relative", action="store_true")
    parser.add_argument("--no-median", action="store_true")
    parser.add_argument("--no-repair", action="store_true")
    parser.add_argument("--factor", type=float, default=6.)
    args = parser.parse_args()
    trials, errors = batch(args.paths or sorted(TRIALS.glob("*/trial.npz")),
                           cutoff=args.cutoff, median3=not args.no_median, relative=args.relative,
                           repair=not args.no_repair, factor=args.factor)
    for message in errors:
        print("跳过", message)
    print(export(trials))
