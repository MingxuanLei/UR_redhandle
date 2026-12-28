"""V2.3 双向 离线输入核验、规划、证据记录与导出。没有设备或回放接口。"""

from __future__ import annotations
import csv
from datetime import datetime
from dataclasses import dataclass, asdict
import json
from pathlib import Path

import numpy as np

from handle_task import ROOT, DIRECTIONS, check_grasp_state, model_info, grasp_info, source, read_json, open_task
from handle_axis import MODES, analyze
from handle_kinematics import geometry, solve

OUTPUT = ROOT / "handle_plans"
# 仅此内容组合已有用户确认。文件名、日期、编号都不能单独替代确认。
CONFIRMED_PAIR = (
    "947c4ad13bfd3b724476f5d97018041cd0e53ccb982bab17c549607877205d4e",
    "49d3ad8fbb35c04602744af37cc828e0bd30b73298b2d1184933e0044363330f",
)
B_TEACH = ROOT / "teach_records" / "teach_ordinary_20261225_223147_149804.npz"
EXAMPLE = (
    ROOT / "handle_motion_results" / "fit_20261225_164347_787873" / "models.json",
    ROOT / "teach_records" / "teach_ordinary_20261225_163524_555873.npz",
)


@dataclass(frozen=True)
class Settings:
    mode: str = "joint_proximal"
    duration: float = 6.0
    interval_ms: float = 8.0
    speed_limit: float = 1.0
    accel_limit: float = 3.0
    jerk_limit: float = 20.0

    def validate(self):
        if self.mode not in MODES:
            raise ValueError("未知模型")
        for key, val in asdict(self).items():
            if key != "mode" and (not np.isfinite(val) or val <= 0):
                raise ValueError("时间及筛查阈值必须为正的有限数值")
        if not (
            1 <= self.duration <= 60
            and 4 <= self.interval_ms <= 50
            and self.duration * 1000 / self.interval_ms <= 10000
        ):
            raise ValueError("时长 1–60 s，间隔 4–50 ms，最多 10000 个区间。")


def from_task(path, direction="A_to_B"):
    if direction not in DIRECTIONS:
        raise ValueError("未知切换方向")
    start = direction[0]
    fixture, paths, ends, _ = open_task(path)
    if not paths.get(start):
        raise ValueError(f"该任务尚无 {start} 位夹持，改用直接选择模型与示教。")
    return paths["model"], paths[start], ends.get(start)


def identify(model_path, teach_path, direction="A_to_B"):
    if direction not in DIRECTIONS:
        raise ValueError("未知切换方向")
    start = direction[0]
    model, teach = source(model_path), source(teach_path)
    doc = json.loads(read_json(model_path))
    with np.load(teach_path, allow_pickle=False) as data:
        check_grasp_state(data, teach["sha256"], start)
        kind = str(data.get("record_type", "legacy"))
        if kind not in (start, "ordinary", "legacy") or "executable" in data:
            raise ValueError(f"只接受 {start} 位示教或含实测 TCP 的普通示教。")
        if bool(data.get("interrupted", False)):
            raise ValueError("不能使用中断的记录。")
        if any(
            k not in data
            for k in (
                "timestamp",
                "ur_q",
                "gripper_open",
                "actual_tcp_pose",
                "sync_valid",
                "robot_timestamp_s",
            )
        ):
            raise ValueError("示教缺少实测 TCP、关节、开度或同步时间戳。")
        fixture = str(data.get("fixture_id", ""))
        length = float(data["timestamp"][-1])
    return dict(
        model=model,
        teach=teach,
        model_id=doc.get("fixture_id", ""),
        teach_id=fixture,
        kind=kind,
        **({"direction": direction} if start == "B" else {}),
        user_confirmed_pair=start == "A" and (model["sha256"], teach["sha256"]) == CONFIRMED_PAIR,
        duration_s=length,
    )


def check_sources(data):
    items = [data["identity"]["model"], data["identity"]["teach"]]
    if "axis" in data:
        items += data["axis"]["source_csv"]
    for entry in items:
        if source(entry["path"]) != entry:
            raise ValueError("原始输入已变化，请重新选择并核实。")


def inspect_pair(identity, end=None, confirmed=False):
    # 确认只对眼前这一对内容生效。不能靠改名、改编号或复用旧界面状态跳过核对。
    direction = identity.get("direction", "A_to_B")
    start = direction[0]
    if identify(identity["model"]["path"], identity["teach"]["path"], direction) != identity:
        raise ValueError("输入文件或身份信息已变化，请重新选择。")
    existing = identity["user_confirmed_pair"] and end is None
    if not (existing or confirmed):
        raise ValueError(f"请先确认同一支架工况及所选窗口的 {start} 位实际夹持。")
    item = model_info(identity["model"]["path"])
    grasp = grasp_info(identity["teach"]["path"], start, end=end, allow_ordinary=True)
    if grasp["actual_tcp_m_rad"] is None:
        raise ValueError(f"{start} 位缺少 TCP 数据。")
    if item["robot_ip"] and grasp["robot_ip"] and item["robot_ip"] != grasp["robot_ip"]:
        raise ValueError("模型和示教的机器人 IP 不一致。")
    if item["sha256"] != identity["model"]["sha256"] or grasp["sha256"] != identity["teach"]["sha256"]:
        raise ValueError("源文件在检查期间被替换。")
    with np.load(grasp["path"], allow_pickle=False) as d:
        teach = {
            k: d[k]
            for k in (
                "timestamp",
                "ur_q",
                "gripper_open",
                "actual_tcp_pose",
                "sync_valid",
                "robot_timestamp_s",
            )
        }
    notes = list(item["notes"])
    # 历史完整任务复算会逐项比较 warnings，保留老数据的原始文本。
    if identity["model_id"] and identity["teach_id"] and identity["model_id"] != identity["teach_id"]:
        notes.append(LEGACY_PAIR_NOTE)
    if identity["kind"] != start:
        notes.append(f"使用普通示教提取 {start} 位参考，仅分析夹稳之后的切换段。")
    qa, ta, tool, alignment = geometry(grasp, teach, notes)
    confirmation = dict(
        same_physical_setup=True,
        **{"held_at_" + start: True},
        basis="operator_confirmed_original_pair_and_tail" if existing else "operator_confirmed_in_panel",
    )
    return dict(
        identity=identity,
        model=item,
        grasp=grasp,
        teach=teach,
        warnings=notes,
        alignment=alignment,
        confirmation=confirmation,
        qa=qa,
        ta=ta,
        tool=tool,
    )


def generate(inputs, cfg=Settings(), progress=lambda text: None):
    cfg.validate()
    check_sources(inputs)
    notes = list(inputs["warnings"])
    progress("双向机构拟合与端点剪影校核")
    direction = inputs["identity"].get("direction", "A_to_B")
    axis, clouds = analyze(inputs["model"], inputs["ta"], cfg.mode, notes, reverse=direction=="B_to_A")
    chosen = axis["models"][cfg.mode]
    c = np.array(chosen["center_mm"]) / 1000
    n = np.array(chosen["axis"])
    arrays, metrics, limits, failed = solve(
        inputs["qa"], inputs["ta"], inputs["tool"], c, n, np.radians(chosen["angle_deg"]), cfg, progress
    )
    arrays["opening_reference"] = np.full(metrics["samples"], inputs["grasp"]["gripper_open"])
    desc = dict(
        schema="redhandle.offline.v2.0",
        executable=False,
        direction=direction,
        scope="fixed fixture, post-grasp only; nominal UR5e; no collision or contact verification",
        created_at=datetime.now().astimezone().isoformat(),
        config=asdict(cfg),
        units="m, rad, s unless indicated. TCP in UR base. 4x4 matrices use column vectors.",
        interpolation="quintic angle; finite differences on the actual uniform time grid",
        collision_checked=False,
        actual_robot_tested=False,
        physical_axis_verified=False,
        checks_failed=failed,
        kinematic_screen_passed=not failed,
        metrics=metrics,
        limits=limits,
        warnings=notes,
        axis=axis,
        **{k: inputs[k] for k in ("identity", "grasp", "confirmation", "alignment")},
    )
    check_sources(desc)
    return dict(report=desc, arrays=arrays, clouds=clouds, inputs=inputs)


LEGACY_PAIR_NOTE = "两个支架编号不同，按人工确认的同一摆放进行离线分析，保留原编号。"
LEGACY_RETREAT_NOTE = "模型、抓取、撤离支架编号不同。请核实摆放、工具和 TCP 一致。"


def display_warnings(notes):
    """旧版编号提示只保留在文件中，界面统一提示实际工况。"""
    return [n for n in notes if n not in (LEGACY_PAIR_NOTE, LEGACY_RETREAT_NOTE)]


def describe(result):
    r = result["report"]
    m = r["metrics"]
    g = r["grasp"]
    a = r["axis"]
    c = a["models"][a["selected"]]
    start, goal = r["direction"].split("_to_")
    align = r["alignment"]
    ident = r["identity"]
    v = lambda x: "  ".join(f"{z:.4f}" for z in x)
    lines = [
        f"{start} → {goal}    夹持后切换段    仅离线研究",
        "数值筛查通过" if not r["checks_failed"] else "筛查超限    " + "、".join(r["checks_failed"]),
        "未验证碰撞、夹持滑移、机械限位或实机执行。下列回代误差仅衡量模型内部一致性。",
        "",
        f"模型 {Path(ident['model']['path']).parent.name}    示教 {Path(ident['teach']['path']).name}    原始类型 {g['record_type']}",
        f"{start} 位窗口 {g['window_s'][0]:.3f}–{g['window_s'][1]:.3f} s    参考帧 {g['reference_index']}（从 0 起）    开度 {g['gripper_open']:.4f}",
        f"{start} 位实际 TCP（m / rad）    " + v(g["actual_tcp_m_rad"]),
        "初始关节（rad）    " + v(g["ur_q_rad"]),
        f"工具偏置来源 {align['offset_source']}    {start} 帧名义模型对齐前偏差 {align['initial_raw_error_mm']:.3f} mm / {align['initial_raw_error_deg']:.3f}°",
        f"局部对齐后，已有示教抽查 {align['teach_samples']} 个时刻，最大偏差 {align['aligned_teach_max_mm']:.3f} mm / {align['aligned_teach_max_deg']:.3f}°",
        "",
        f"采用 {MODES[a['selected']]}    视觉特征半径 {c['radius_mm']:.3f} mm    TCP 半径 {m['tcp_radius_mm']:.3f} mm",
        "轴上一点（mm）    " + v(c["center_mm"]) + "    轴方向    " + v(c["axis"]),
        f"{goal} 位 TCP 预测（mm）    " + v(c[f"tcp_{goal}_mm"]),
        f"按同一个刚体变换推算 {goal} 位，近端 / 质心的端点偏差为 {c['endpoint_check_mm']['proximal']:.3f} / {c['endpoint_check_mm']['centroid']:.3f} mm。",
        "两段端点剪影长轴估计    "
        + (" / ".join(f"{x:.2f}°" for x in a["shape_sweep_deg"].values()) or "缺少原图或条件不满足"),
        "剪影按候选轴校正透视，只用于对比，未测量真实铰轴。",
        "",
        f"各模型均按 {start} → {goal} 方向对比    角度 / 与所选预测终点的差异（位置、姿态）",
    ]
    for k, x in a["models"].items():
        lines.append(
            f"{MODES[k]}    {x['angle_deg']:.3f}°    {x[f'tcp_{goal}_diff_mm']:.3f} mm    {x[f'tcp_{goal}_diff_deg']:.3f}°"
        )
    lines.extend(
        [
            "",
            f"逆解 {m['ik_solved']}/{m['samples']}    实际采样间隔 {m['interval_ms']:.4f} ms",
            f"最大回代偏差 {m['max_position_error_mm']:.3g} mm / {m['max_orientation_error_deg']:.3g}°    TCP 圆约束偏差 {m['max_constraint_error_mm']:.3g} mm",
            f"最大关节步长 {m['max_joint_step_rad']:.5f} rad    峰值速度 {m['max_speed_rad_s']:.4f} rad/s    加速度 {m['max_accel_rad_s2']:.4f} rad/s²    加加速度 {m['max_jerk_rad_s3']:.4f} rad/s³",
            f"归一化雅可比最小奇异值 {m['min_scaled_singular']:.4f}    最大条件数 {m['max_scaled_condition']:.2f}",
            f"筛查阈值（非设备限值）    速度 {r['config']['speed_limit']:g} rad/s    加速度 {r['config']['accel_limit']:g} rad/s²    加加速度 {r['config']['jerk_limit']:g} rad/s³",
            "关节最小值（rad）    " + v(m["min_q_rad"]),
            "关节最大值（rad）    " + v(m["max_q_rad"]),
            "",
            "需复核",
            *["• " + w for w in display_warnings(r["warnings"])],
        ]
    )
    return "\n".join(lines)


def export(result, root=OUTPUT, figures=None):
    """仅生成全新离线目录，输出不具备 PV 回放字段。report.json 最后写入。"""
    report = result["report"]
    check_sources(report)
    target = Path(root) / datetime.now().strftime(report["direction"] + "_%Y%m%d_%H%M%S_%f")
    target.mkdir(parents=True, exist_ok=False)
    arr = result["arrays"]
    with (target / "offline_plan.npz").open("xb") as f:
        np.savez_compressed(f, **arr, direction=report["direction"], executable=False, record_type="offline_plan")
    cols = [
        "time_s",
        "theta_rad",
        "opening_reference",
        "position_error_mm",
        "orientation_error_deg",
        "constraint_error_mm",
        "sigma_min",
        "jacobian_condition",
        "tcp_speed_m_s",
        "angular_speed_rad_s",
    ]
    blocks = [arr[k] for k in cols]
    for name in ("q_rad", "qd_rad_s", "qdd_rad_s2", "jerk_rad_s3"):
        cols.extend(f"J{i+1}_{name}" for i in range(6))
        blocks.append(arr[name])
    for name in ("target_base_tcp_m", "fk_base_tcp_m"):
        cols.extend(f"{name}_{k}" for k in ("x", "y", "z"))
        blocks.append(arr[name][:, :3, 3])
        cols.extend(f"{name}_R{i}{j}" for i in range(3) for j in range(3))
        blocks.append(arr[name][:, :3, :3].reshape(-1, 9))
    with (target / "trajectory.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(cols)
        writer.writerows(np.column_stack(blocks))
    (target / "summary.txt").write_text(describe(result), encoding="utf-8-sig")
    if figures:
        figures(result, target)
    (target / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8"
    )
    return target
