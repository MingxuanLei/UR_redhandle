"""V2.7.1 静止空载记录、姿态与质量计算。只依赖数值库，接收器由调用方提供。"""
from datetime import datetime
from pathlib import Path
from collections import deque
import json
import re
import time

import numpy as np
import handle_multisource as multi
from scipy.spatial.transform import Rotation

MODE = "static_unloaded"
# 仅用于数据筛查，不是运动控制参数。
QD_LIMIT = .005
POS_MM = .5
ROT_DEG = .2
OPEN_SPAN = .01


def check_name(name):
    if not re.fullmatch(r"[\w-]{1,36}", name, re.UNICODE) or name.startswith("-"):
        raise ValueError("实验名请使用 1～36 个汉字、字母、数字、下划线或连字符，首字符不能为连字符。")


def angle_difference(a, b):
    return np.rad2deg((Rotation.from_rotvec(a).inv() * Rotation.from_rotvec(b)).magnitude())


def references(path):
    """Read-only pose samples. Never produce executable commands."""
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8-sig"))
    direction = meta.get("direction")
    if direction not in ("A_to_B", "B_to_A"):
        raise ValueError("请选择包含方向和完整旋转段的双向任务日志。")
    with np.load(path, allow_pickle=False) as src:
        phase = src["phase"]
        opening = src.get("opening")
        if opening is not None and opening.shape != phase.shape:
            opening = None
        tcp = src["tcp"]
        angle = np.rad2deg(src["theta_ref_rad"])
        stamp = src["robot_s"]
    ids = np.flatnonzero(phase == 2)
    if (len(ids) < 5 or not np.isfinite(angle[ids]).all() or np.ptp(angle[ids]) < 1
            or not np.any(phase == 1) or not np.any(phase == 3)):
        raise ValueError("需要包含阶段 1、2、3 的完整旋转记录。")
    if (meta.get("samples", len(phase)) != len(phase)
            or meta.get("mode") not in ("fused", "autonomous_v2_5")
            or meta.get("task", {}).get("direction", direction) != direction):
        raise ValueError("仅支持同一组完整任务或自主任务的 trial.npz 和 trial.json。")
    travel = float(angle[ids].max())
    midpoints = (7., travel/2, 40.) if 43 < travel < 52 else (.15*travel, .5*travel, .85*travel)
    points = [np.flatnonzero(phase == 1)[-1],
              *(ids[np.argmin(abs(angle[ids]-x))] for x in midpoints),
              np.flatnonzero(phase == 3)[-1]]
    result = []
    for j, i in enumerate(points):
        if not np.isfinite(tcp[i]).all() or tcp[i].shape != (6,):
            raise ValueError("参考姿态缺失。")
        gap = float(opening[i]) if opening is not None else np.nan
        result.append(dict(opening=gap if 0 <= gap <= 1 else None,
                           label=direction.replace("_to_", "")+f"{j+1:02d}",
                           progress_deg=float(angle[i]) if j in (1,2,3) else (0. if not j else travel),
                           source=str(path), row=int(i), time_s=float(stamp[i]-stamp[0]),
                           rotvec_rad=tcp[i, 3:].tolist()))
    return result


class PosePreview:
    """Short rolling screen of sampled feedback, never an authorization to move."""
    def __init__(self):
        self.frames = deque(maxlen=100)
        self.last_host = self.last_stamp = None

    def reset(self):
        self.frames.clear()
        self.last_host = self.last_stamp = None

    def update(self, stamp, tcp, qd, speed, opening, now):
        if not np.isfinite(stamp) or not np.isfinite([*tcp, *qd, *speed]).all():
            self.reset()
            return "反馈无效"
        if self.last_stamp is not None:
            dt = stamp - self.last_stamp
            if dt <= 0 or dt > .5 or now - self.last_host > .5:
                self.reset()
                if dt <= 0:
                    self.last_stamp, self.last_host = stamp, now
                    return "反馈未更新"
        self.last_stamp, self.last_host = stamp, now
        if (max(map(abs, qd)) > QD_LIMIT or np.linalg.norm(speed[:3]) > .001
                or np.linalg.norm(speed[3:]) > .01):
            self.frames.clear()
            return "运动中"
        self.frames.append((stamp, tcp, qd, np.nan if opening is None else opening))
        while len(self.frames) > 1 and stamp - self.frames[1][0] >= 1.:
            self.frames.popleft()
        if stamp - self.frames[0][0] < 1.:
            return "等待停稳"
        _, poses, velocities, gaps = zip(*self.frames)
        stats, _ = pose_stats(np.asarray(poses), np.asarray(velocities), np.asarray(gaps))
        if stats["motion_flag"]:
            return "位姿或开度变化"
        return "已静止" if stats["opening_frames"] == len(gaps) else "机械臂静止·夹爪待核实"


def pose_stats(tcp, qd, opening, reference=None):
    """Keep all frames. Summarize variation about median position and SO(3) mean."""
    if not np.isfinite(tcp).all() or not np.isfinite(qd).all():
        raise ValueError("静止记录的 TCP 或关节速度含无效值。")
    pos = np.median(tcp[:, :3], axis=0)
    rot = Rotation.from_rotvec(tcp[:, 3:]).mean().as_rotvec()
    delta = np.linalg.norm(tcp[:, :3] - pos, axis=1)*1000
    angle = angle_difference(rot, tcp[:, 3:])
    speed = np.max(np.abs(qd), axis=1)
    flagged = (speed > QD_LIMIT) | (delta > POS_MM) | (angle > ROT_DEG)
    valid = opening[np.isfinite(opening)]
    span = float(np.ptp(valid)) if len(valid) else None
    pose = dict(position_m=pos.tolist(), rotvec_rad=rot.tolist(),
                peak_position_mm=float(delta.max()), peak_angle_deg=float(angle.max()),
                peak_qd_rad_s=float(speed.max()), flagged_frames=int(flagged.sum()),
                opening_median=float(np.median(valid)) if len(valid) else None,
                opening_span=span, opening_frames=len(valid),
                limits=dict(qd_rad_s=QD_LIMIT, position_mm=POS_MM, angle_deg=ROT_DEG, opening_span=OPEN_SPAN),
                motion_flag=bool(flagged.any() or (span is not None and span > OPEN_SPAN)))
    if reference:
        pose["reference_error_deg"] = float(angle_difference(reference["rotvec_rad"], rot))
    return pose, dict(position_delta_mm=delta, orientation_delta_deg=angle,
                      max_abs_qd_rad_s=speed, motion_flag=flagged.astype(int))


def static_summary(meta, t, raw, filtered, aux, components, quality):
    issues = []
    opening = aux.get("opening", np.full(len(t), np.nan))
    pose, extra = pose_stats(aux["tcp"], aux["qd_rad_s"], opening, meta.get("reference"))
    if pose["motion_flag"]:
        issues.append("检测到运动或开度变化")
    if quality["gaps"]:
        issues.append("采样有间隙")
    if meta.get("termination") not in ("timer", "manual"):
        issues.append("采集未正常结束")
    if t[-1] < 5:
        issues.append("有效时长不足 5 秒")
    win = t[-1] * .2
    def describe(x):
        return dict(mean=float(x.mean()), median=float(np.median(x)), std=float(x.std()),
                    peak_to_peak=float(np.ptp(x)), rms=float(np.sqrt(np.mean(x*x))),
                    drift=float(np.median(x[t >= t[-1]-win]) - np.median(x[t <= win])))
    channels = []
    for name, x, y in zip(components, raw.T, filtered.T):
        channels.append(dict(channel=name, **{"raw_"+k: v for k,v in describe(x).items()}, **describe(y)))
    return dict(name=meta["name"], pose=pose, reference=meta.get("reference"),
                payload=meta.get("payload"), note=meta.get("note",""), ip=meta.get("ip"),
                termination=meta.get("termination"), issues=issues, channels=channels), extra


def collect(receiver, *, config, root, stop, abort, feedback, opening, save, notify,
            control=None, allowed=lambda: False):
    """Read coherent frames only. Neither owns nor changes any robot session."""
    name = config["name"]
    check_name(name)
    duration = config["requested_s"]
    if not 1 <= duration <= 600:
        raise ValueError("采集时长需为 1～600 秒。")
    if stop.is_set() or abort.is_set():
        return False
    folder = Path(root)/f"static_{name}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    folder.mkdir(parents=True, exist_ok=False)
    meta = dict(config, mode=MODE, result="采集中", termination="incomplete",
                phases={"0":"静止空载"}, sent=0, wrench_order="Fx Fy Fz (N), Mx My Mz (Nm)",
                pose_order="x y z (m), rx ry rz (rad)")
    multi.tool_info(meta, receiver, control)
    rows = []
    save(folder, meta, rows)
    notify("folder", str(folder))
    start = fresh = time.monotonic()
    elapsed = 0.
    previous = None
    stationary_since = None
    sampler = multi.StaticTorque(control, receiver, meta, start, stop, abort, allowed)
    try:
        while not stop.is_set():
            if abort.is_set():
                raise RuntimeError("工作站已中止会话。")
            if not receiver.isConnected():
                raise RuntimeError("RTDE 接收连接中断。")
            if receiver.getSafetyMode() != 1 or receiver.getRobotMode() != 7:
                raise RuntimeError("需要机器人 RUNNING、NORMAL 状态。采集不会更改机器人状态。")
            now = time.monotonic()
            if now-fresh > 1. or now-start > duration+3:
                raise RuntimeError("控制器时间戳停滞或有效反馈超时。")
            stamp, q, qd, tcp, speed, wrench = feedback(receiver)
            if np.isfinite(stamp) and previous is not None and stamp < previous:
                raise RuntimeError("控制器时间戳倒退。")
            if np.isfinite(stamp) and stamp != previous:
                if not np.isfinite([*q, *qd, *tcp, *speed, *wrench]).all():
                    raise RuntimeError("机器人反馈存在无效值。")
                if previous is not None and stamp - previous > 1:
                    raise RuntimeError("控制器反馈中断超过 1 秒。")
                if previous is not None and stamp-previous > .05:
                    stationary_since = sampler.latest = None
                previous, fresh = stamp, now
                gap = opening()
                row = dict(host_s=now-start, robot_s=stamp, phase=0, q_rad=q, qd_rad_s=qd,
                           tcp=tcp, tcp_speed=speed, wrench=wrench,
                           opening=gap if gap is not None and 0 <= gap <= 1 else np.nan)
                row.update(multi.supplement(receiver, stamp))
                rows.append(row)
                if (max(map(abs, qd)) <= QD_LIMIT and np.linalg.norm(speed[:3]) <= .001
                        and np.linalg.norm(speed[3:]) <= .01):
                    if stationary_since is None:
                        stationary_since = stamp
                    if stamp-stationary_since >= .3:
                        sampler.latest = now
                else:
                    stationary_since = sampler.latest = None
                elapsed = stamp-rows[0]["robot_s"]
                if len(rows) % 5 == 1:
                    notify("live", (elapsed, len(rows), row))
                if elapsed >= duration-1e-7:
                    break
            time.sleep(.001)  # Avoid coarse timed Event waits on Windows.
        if not rows:
            raise RuntimeError("已停止，未取得有效反馈。")
        meta["termination"] = "manual" if stop.is_set() else "timer"
        meta["result"] = "手动停止" if stop.is_set() else "定时完成"
    except Exception as exc:
        meta.update(result=f"采集中止，{exc}", termination="interrupted")
        raise
    finally:
        sampler.close(rows)
        if rows:
            pose, _ = pose_stats(*(np.array([r[k] for r in rows]) for k in
                                   ("tcp","qd_rad_s","opening")), config.get("reference"))
            meta["pose"] = pose
        save(folder, meta, rows)
        notify("done", meta)
    return True
