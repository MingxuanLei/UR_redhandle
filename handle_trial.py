"""V2.1 固定支架单向验证。只复用工作站现有 RTDE 会话，不建立设备连接。"""
import csv
import hashlib
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import handle_multisource as multi
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, Slerp

import handle_plan
from handle_kinematics import pose_matrix, error
from redhandle_coordinator import feedback
from ur_pv import TELEOP_PERIOD_S

ROOT = Path(__file__).resolve().parent / "handle_trials"
MIN_PERCENT, DEFAULT_PERCENT, MAX_PERCENT = 5, 10, 100


def require(ok, text):
    if not ok:
        raise ValueError(text)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class Candidate:
    path: Path
    hashes: tuple
    report: dict
    arrays: dict

    def verify(self):
        require(self.hashes == (digest(self.path), digest(self.path.with_name("report.json"))),
                "规划文件或报告已改变，请重新加载。")
        handle_plan.check_sources(self.report)


def load_candidate(path):
    p = Path(path).resolve()
    r = p.with_name("report.json")
    hashes = digest(p), digest(r)
    d = json.loads(r.read_text(encoding="utf-8-sig"))
    require(d["schema"] == "redhandle.offline.v2.0" and d["direction"] in handle_plan.DIRECTIONS
            and d["executable"] is False and d["kinematic_screen_passed"] is True
            and d["checks_failed"] == [], "仅支持数值筛查通过的 双向规划。")
    direction = d["direction"]
    require(direction == d["identity"].get("direction", "A_to_B")
            and d["grasp"]["state"] == direction[0]
            and d["confirmation"].get("held_at_" + direction[0]) is True,
            "规划方向、夹持状态或确认信息不一致。")
    handle_plan.check_sources(d)
    # 显式传入结束时刻会被视为手动选点。标记和末段应从原示教文件重新读取。
    end = d["grasp"]["window_s"][1] if d["grasp"]["method"] == "manual" else None
    pair = handle_plan.inspect_pair(d["identity"], end, confirmed=True)
    result = handle_plan.generate(pair, handle_plan.Settings(**d["config"]))
    ref = result["report"]
    require(ref["kinematic_screen_passed"] and ref["grasp"] == d["grasp"], "复算结果与报告不符。")
    a = result["arrays"]
    with np.load(p, allow_pickle=False) as src:
        require(str(src.get("direction", "A_to_B")) == direction, "轨迹与报告方向不一致。")
        require(str(src["record_type"]) == "offline_plan" and src["executable"].item() is False,
                "文件类型或执行标记异常。")
        for k, expected in a.items():
            actual = src[k]
            require(actual.shape == expected.shape and np.isfinite(actual).all()
                    and np.allclose(actual, expected, atol=1e-7, rtol=1e-6), f"复算不一致：{k}")
            expected.flags.writeable = False
    require(np.all(np.diff(a["theta_rad"]) > 0) and
            np.allclose(np.diff(a["time_s"]), TELEOP_PERIOD_S, atol=1e-6),
            "实机验证仅支持角度幅值单调递增、8 ms 的规划。")
    plan = Candidate(p, hashes, ref, a)
    plan.verify()
    return plan


def deviation(actual, goal):
    delta = error(goal, pose_matrix(actual))
    return np.linalg.norm(delta[:3])*1000, np.degrees(np.linalg.norm(delta[3:]))


def read_sample(c):
    require(c.ready(c.dashboard.fresh()) and c.session_ok and not c.active and not c.saving,
            "需要本工作站独占的有效 RTDE 会话，请先停止遥操作、记录和回放。")
    return read_live_sample(c)


def read_live_sample(c):
    """共享反馈检查。调用方须已验证独占控制权。"""
    r = c.ur.rtde_r
    require(r.isConnected() and r.getSafetyMode() == 1 and r.getRuntimeState() == 2
            and not r.isProtectiveStopped() and not r.isEmergencyStopped(), "实时运行或安全状态异常。")
    for _ in range(3):
        stamp, q, qd, tcp, speed, wrench = feedback(r)
        if math.isfinite(stamp):
            break  # feedback 在读取期间跨帧时会返回 NaN
    require(np.isfinite([stamp, *q, *qd, *tcp, *speed, *wrench]).all(), "RTDE 反馈缺失或非有限。")
    opening = c.gripper.get_actual_opening() if c.gripper.feedback_is_fresh() else None
    return stamp, np.array(q), np.array(qd), np.array(tcp), np.array(wrench), opening


def assess(c, plan, sample, contact):
    stamp, q, qd, tcp, wrench, opening = sample
    a = plan.arrays
    dq = np.max(abs(q-a["q_rad"][0]))
    mm, deg = deviation(tcp, a["target_base_tcp_m"][0])
    gap = abs(opening-a["opening_reference"][0]) if opening is not None else math.inf
    gap_text = f"{gap:.4f}" if math.isfinite(gap) else "无反馈"
    info = (f"起点偏差   关节 {dq:.4f} rad   TCP {mm:.2f} mm / {deg:.2f}°   "
            f"开度 {gap_text}   |F| {np.linalg.norm(wrench[:3]):.2f} N   "
            f"|M| {np.linalg.norm(wrench[3:]):.3f} N·m")
    require(c.ur.ip == plan.report["grasp"]["robot_ip"], "当前 UR IP 与示教不一致。")
    require(dq <= .005 and mm <= 1 and deg <= .5 and max(abs(qd)) < .005,
            info+"。未达起点条件，不自动移至夹持起点。")
    require(not contact or gap <= .02, info+"。请检查夹爪反馈和实际夹持。")
    return info


def command_path(plan, fraction, rate, initial):
    # 每次都从示教夹持位出发，按机构角度截取。两端平滑减速，不从截断点跳入。
    require(fraction in (.1, .25, .5, .75, 1.) and rate in (.05, .1, .25), "无效试验范围或速率。")
    a = plan.arrays
    theta = a["theta_rad"]
    end = np.interp(theta[-1]*fraction, theta, a["time_s"])
    steps = math.ceil(1.875*end / (rate*TELEOP_PERIOD_S))
    x = np.linspace(0., 1., steps+1)
    u = x**3*(10-15*x+6*x*x)
    t = end*u
    def interp(arr):
        return np.stack([np.interp(t, a["time_s"], col) for col in arr.T], axis=1)
    q = interp(a["q_rad"])
    q += (1-u[:, None])*(initial-q[0])
    require(np.max(abs(np.diff(q, axis=0)))/TELEOP_PERIOD_S <= .15, "试验目标速度超出软件筛查范围。")
    poses = a["target_base_tcp_m"]
    rot = Slerp(a["time_s"], Rotation.from_matrix(poses[:, :3, :3].copy()))
    targets = np.column_stack((interp(poses[:, :3, 3]), rot(t).as_rotvec()))
    return q, np.interp(t, a["time_s"], theta), targets


def rotation_steps(plan, percent):
    require(MIN_PERCENT <= percent <= MAX_PERCENT, "旋转速度超出可选范围。")
    seconds = float(plan.arrays["time_s"][-1]) * 100 / percent
    return math.ceil(round(seconds / TELEOP_PERIOD_S, 8))


def rotation_path(plan, percent, initial):
    """按原规划时间轴缩放，保留规划已有的五次加减速，不重复施加时间曲线。"""
    a = plan.arrays
    source = a["time_s"]
    steps = rotation_steps(plan, percent)
    t = np.linspace(0., source[-1], steps+1)
    u = t/source[-1]
    q = CubicSpline(source, a["q_rad"], bc_type="clamped")(t)
    q += (1-u**3*(10-15*u+6*u*u))[:,None]*(initial-q[0])
    q[[0,-1]] = initial, a["q_rad"][-1]
    config = plan.report["config"]
    limits = (min(.30, config["speed_limit"]), min(3., config["accel_limit"]),
              min(20., config["jerk_limit"]))
    for order,limit in enumerate(limits,1):
        peak = np.max(abs(np.diff(q,n=order,axis=0)))/TELEOP_PERIOD_S**order
        require(peak <= limit, "旋转段动态筛查失败，请降低速度。")
    poses = a["target_base_tcp_m"]
    rot = Slerp(source, Rotation.from_matrix(poses[:,:3,:3].copy()))
    xyz = CubicSpline(source, poses[:,:3,3], bc_type="clamped")(t)
    return q, np.interp(t,source,a["theta_rad"]), np.column_stack((xyz,rot(t).as_rotvec()))


def check_tracking(q, tcp, i, start, actual, pose, stamp, since, send):
    # 以新反馈帧为单位，在已发出的指令中寻找匹配点，避免把传输滞后当成横向偏离。
    first = max(start,i-round(.16/TELEOP_PERIOD_S))
    end = max(first+1,i)
    j = first+int(np.argmin(np.linalg.norm(q[first:end]-actual,axis=1)))
    delta = abs(actual-q[j])
    axis = int(delta.argmax())
    dq = delta[axis]
    mm,deg = deviation(pose,pose_matrix(tcp[j]))
    if dq < .025 and mm < 6 and deg < 2:
        return None
    detail = (f"第 {i} 点，匹配参考 {j}，J{axis+1} 偏差 {dq:.4f} rad，"
              f"TCP 偏差 {mm:.2f} mm / {deg:.2f}°")
    require(dq < .05 and mm < 6 and deg < 2, "路径偏离过大，已中止。"+detail)
    if since is None:
        send(("warning","关节偏差，继续监测。"+detail))
        return stamp
    require(stamp-since < .12, "持续失跟，已中止。"+detail)
    return since


def validate_joint_path(q):
    """Vectorized nominal joint-range check. Controller-specific restrictions are separate."""
    require(q.ndim == 2 and q.shape[1] == 6 and len(q)>0 and np.isfinite(q).all()
            and np.max(abs(q)) <= 2*np.pi, "关节路径无效或超界。")


def check_force(w, zero, limits):
    for vec in (w, w-zero):
        require(np.linalg.norm(vec[:3]) < limits[0], "达到力停止阈值。")
        require(np.linalg.norm(vec[3:]) < limits[1], "达到力矩停止阈值。")


def save(folder, meta, rows):
    if rows:
        data = {k: np.array([v[k] for v in rows]) for k in rows[0]}
        multi.summarize(meta, data)
        w = data["wrench"]
        meta.update(peak_N=float(np.linalg.norm(w[:,:3],axis=1).max()),
                    peak_Nm=float(np.linalg.norm(w[:,3:],axis=1).max()),
                    duration_s=float(data["robot_s"][-1]-data["robot_s"][0]))
        np.savez_compressed(folder/"trial.npz", **data, record_type="validation", executable=False)
        with (folder/"trial.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow([name for k, v in data.items() for name in
                             ([k] if v.ndim == 1 else [f"{k}_{j+1}" for j in range(v.shape[1])])])
            writer.writerows(np.column_stack(list(data.values())))
    meta["samples"] = len(rows)
    (folder/"trial.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def run_trial(c, plan, options, stop, send, root=ROOT):
    """在唯一工作线程运行。采集模式不调用任何控制接口。"""
    move = options["mode"] != "record"
    contact = options["mode"] == "contact"
    require(options["mode"] in ("record", "clear", "contact"), "未知任务")
    require(not c.demo and not c.halt.is_set(), "当前禁止设备操作。")
    logging = options.get("log_wrench", True)
    limits = None
    if move and "limits" in options:
        limits = np.array(options["limits"], dtype=float)
        require(limits.shape == (2,) and np.isfinite(limits).all() and min(limits)>0, "请填写现场核准的停止阈值。")
    if move:
        require(options.get("confirmed") is True, "未确认现场条件。")
        plan.verify()
    folder = Path(root)/datetime.now().strftime("trial_%Y%m%d_%H%M%S_%f")
    meta = dict(options, result="未完成", ip=c.ur.ip, fixture=c.fixture_id, sent=0,
                plan=str(plan.path) if plan else None, hashes=plan.hashes if plan else None,
                wrench_order="Fx Fy Fz (N), Mx My Mz (Nm), getActualTCPForce",
                pose_order="x y z (m), rx ry rz (rad)", scope=plan.report["direction"] if move else "record")
    rows = []
    if plan:
        meta.update(direction=plan.report["direction"],identity=plan.report["identity"],warnings=plan.report["warnings"])
    if logging:
        folder.mkdir(parents=True)
        save(folder, meta, rows)
        send(("folder", str(folder)))
    commanded = False
    started = time.monotonic()
    latest = started
    last = since = None
    zero = np.zeros(6)
    def guard():
        if stop.is_set() or c.halt.is_set():
            raise InterruptedError("收到停止请求")
    def capture(phase, goal=None, theta=np.nan, target=None):
        nonlocal latest, last, since
        guard()
        sample = read_sample(c)
        stamp, q, qd, tcp, wrench, opening = sample
        now = time.monotonic()
        if last is not None:
            require(now-latest < .12 and 0 <= stamp-last < .12, "反馈中断或时间戳异常。")
        new_frame = last != stamp
        if new_frame:
            latest, last = now, stamp
            row = dict(host_s=now-started, robot_s=stamp, phase=phase,
                       theta_ref_rad=theta, q_target_rad=goal if goal is not None else np.full(6,np.nan),
                       q_rad=q, qd_rad_s=qd, tcp_target=target if target is not None else np.full(6,np.nan),
                       tcp=tcp, wrench=wrench, wrench_delta=wrench-zero,
                       opening=opening if opening is not None else np.nan)
            if logging:
                row.update(multi.supplement(getattr(c.ur, "rtde_r", None), stamp))
            if logging or phase == 1:
                rows.append(row)
            if logging:
                send(("sample", row))
        if move:
            if limits is not None:
                check_force(wrench, zero, limits)
            if contact:
                require(opening is not None and abs(opening-plan.arrays["opening_reference"][0])<=.02,
                        "夹爪反馈失效或开度变化过大。")
            if phase==2 and new_frame:
                since = check_tracking(qs,poses,meta["sent"],0,q,tcp,stamp,since,send)
            elif phase!=2 and goal is not None:
                require(max(abs(q-goal)) < .025, "关节跟踪偏差过大。")
                mm, deg = deviation(tcp, pose_matrix(target))
                require(mm < 6 and deg < 2, "TCP 跟踪偏差过大。")
        return sample
    try:
        c.check_motion()
        if logging:
            multi.tool_info(meta, getattr(c.ur, "rtde_r", None), c.ur.rtde_c if move else None)
            guard()
        if not move:
            while not stop.is_set():
                capture(0)
                stop.wait(.005)
            meta["result"] = "采集结束"
        else:
            ctl = c.ur.rtde_c
            send(("status","正在核对起点和控制器限位…"))
            initial = read_sample(c)
            assess(c, plan, initial, contact)
            if "rotation_percent" in options:
                require(options["fraction"] == 1., "调速仅适用于全程旋转。")
                qs, angles, poses = rotation_path(plan, options["rotation_percent"], initial[1])
            else:
                qs, angles, poses = command_path(plan, options["fraction"], options["rate"], initial[1])
            meta.update(steps=len(qs), target_deg=float(np.degrees(angles[-1])))
            validate_joint_path(qs)
            guard()
            require(c.ready(c.dashboard.fresh()), "限位检查时会话失效。")
            require(ctl.isJointsWithinSafetyLimits(qs[-1].tolist()), "旋转终点控制器关节限位检查未通过。")
            guard()
            c.check_motion()
            send(("status","采集静止基线，随后开始运动"))
            started = time.monotonic()
            while time.monotonic()-started < .6:
                current = capture(1)
                assess(c, plan, current, contact)
                require(max(abs(current[1]-qs[0])) < .001, "检查期间起点已变化。")
                stop.wait(.01)
            require(len(rows)>=10, "基线反馈不足。")
            zero = np.median([r["wrench"] for r in rows],axis=0)
            meta["baseline"] = zero.tolist()
            for row in rows:
                row["wrench_delta"] = row["wrench"]-zero
            guard()
            c.preparation_done = False
            send(("status","正在验证轨迹并采集六维力"))
            previous = time.monotonic()
            for q, angle, pose in zip(qs, angles, poses):
                tick = ctl.initPeriod()
                capture(2,q,angle,pose)
                guard()
                now = time.monotonic()
                require(now-previous < .04, "伺服周期超时。")
                previous = now
                commanded = True
                require(c.ur.servo_j(q.tolist(), TELEOP_PERIOD_S), "伺服指令未确认。")
                meta["sent"] += 1
                ctl.waitPeriod(tick)
            meta["result"] = "指令序列完成，待检查实际终点"
    except InterruptedError as exc:
        meta["result"] = str(exc)
    except Exception as exc:
        meta["result"] = str(exc)
        raise
    finally:
        try:
            if commanded:
                try:
                    require(ctl.servoStop(), "伺服停止未确认，请立即检查现场。")
                except Exception as exc:
                    c.request_stop()
                    meta["result"] = f"停止异常：{exc}"
                    raise
                if meta["result"].startswith("指令序列完成"):
                    deadline = time.monotonic()+.5
                    while time.monotonic()<deadline:
                        final = capture(3,qs[-1],angles[-1],poses[-1])
                        stop.wait(.01)
                    mm, deg = deviation(final[3],pose_matrix(poses[-1]))
                    meta.update(end_mm=float(mm),end_deg=float(deg))
                    require(mm<=2 and deg<=1 and max(abs(final[2]))<.005 and
                            max(abs(final[1]-qs[-1]))<.01, "终点偏差或静止检查未通过。")
                    meta["result"] = "轨迹跟踪完成，机构状态需现场确认"
        except Exception as exc:
            meta["result"] = str(exc)
            raise
        finally:
            if logging:
                save(folder,meta,rows)
            send(("result",meta["result"]))
    return meta["result"]


def replay_teach(c, path, fingerprint, params, logging, root, stop, send, *, zero_ft=False):
    """普通示教仍由已有 PV 线程独占运动控制。这里只旁路读取 RTDE。"""
    require(not c.demo and not c.active and not c.saving and not c.halt.is_set(), "设备忙或已停止。")
    require(digest(path) == fingerprint and c.load_trajectory(str(path))
            and digest(path) == fingerprint, "示教已变化或支架不匹配，请重新加载。")
    folder = Path(root)/datetime.now().strftime("teach_%Y%m%d_%H%M%S_%f")
    meta = dict(mode="ordinary", source=str(path), sha256=fingerprint, result="待启动",
                ip=c.ur.ip, fixture=c.fixture_id, wrench_order="Fx Fy Fz (N), Mx My Mz (Nm)")
    rows = []
    if logging:
        folder.mkdir(parents=True)
        save(folder, meta, rows)
        send(("folder",str(folder)))
    started = time.monotonic()
    try:
        c.check_motion()
        require(not stop.is_set() and not c.halt.is_set(), "已取消启动")
        if logging:
            multi.tool_info(meta, c.ur.rtde_r, getattr(c.ur, "rtde_c", None))
            c.check_motion()
            require(not stop.is_set() and not c.halt.is_set(), "已取消启动")
        if logging and zero_ft:
            from handle_ft_zero import zero_before_recording
            meta["ft_zero"] = zero_before_recording(c, stop, lambda msg: send(("status", msg)))
            save(folder, meta, rows)
            c.check_motion()
            require(not stop.is_set() and not c.halt.is_set(), "已取消启动")
        require(c.start_replay(*params), "示教回放未启动，请查看日志。")
        owner = c.replay_owner
        try:
            while owner and owner.is_alive():
                if stop.is_set() or c.halt.is_set():
                    c.stop_replay()
                    break
                if logging:
                    stamp,q,qd,tcp,speed,force = feedback(c.ur.rtde_r)
                    if (np.isfinite([stamp,*q,*qd,*tcp,*force]).all()
                            and (not rows or stamp > rows[-1]["robot_s"])):
                        row = dict(host_s=time.monotonic()-started,robot_s=stamp,
                                   q_rad=q,qd_rad_s=qd,tcp=tcp,tcp_speed=speed,wrench=force)
                        row.update(multi.supplement(c.ur.rtde_r, stamp))
                        rows.append(row)
                        send(("sample",row))
                owner.join(.005)
        except Exception:
            c.stop_replay()
            raise
        meta["result"] = ("已转入人工接管" if c.teleop_running else
                          "已停止" if stop.is_set() or c.halt.is_set() else "回放线程结束，结果见运行日志")
        if logging and not rows:
            raise RuntimeError("未采到有效六维力数据。")
    except Exception as exc:
        meta["result"] = str(exc)
        raise
    finally:
        if logging:
            save(folder,meta,rows)
    send(("result",meta["result"]))
    return not stop.is_set() and not c.halt.is_set()
