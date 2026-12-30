"""V2.5 完整任务回放。只使用当前协调器，不建立新的控制会话。"""
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import handle_multisource as multi

from handle_trial import (read_sample, assess, deviation, pose_matrix, require, save,
                          validate_joint_path, check_tracking, DEFAULT_PERCENT)
from handle_fusion import DT, playback_data
from handle_autonomous import AutonomousTask, auto_playback, DEFAULT_RETREAT, OPEN_MIN
from ur_pv import GRIPPER_TARGET_PERIOD_S, GRIPPER_FEEDBACK_TIMEOUT_S


START_TOL = .02


def valid_opening(value):
    return value is not None and np.isfinite(value) and 0 <= value <= 1


def run_fused(c, task, logging, root, stop, send, rotation_percent=DEFAULT_PERCENT, follow=None,
              *, confirmed_empty_opening=None, retreat_percent=DEFAULT_RETREAT, zero_ft=False, dynamic_free=False, zero_reference=None):
    """Only an explicit empty-gripper confirmation can authorize an opening command before moveJ."""
    require(not c.demo and not c.active and not c.saving and not c.halt.is_set(), "设备忙或已停止。")
    task.verify()
    require(c.ur.ip == task.rotation.report["grasp"]["robot_ip"], "UR 地址与示教不一致。")
    auto = isinstance(task, AutonomousTask)
    require(not dynamic_free or (auto and logging), "动态空载需要自主任务和力觉记录。")
    if auto:
        a, timing = auto_playback(task, rotation_percent, retreat_percent)
    else:
        a, timing = playback_data(task, rotation_percent)
    # SciPy 的 from_rotvec 需要可写缓冲区，保留任务原数组只读。
    q, tcp, openings = a["q_rad"], a["tcp_m_rad"].copy(), a["opening_reference"]
    start_open = float(openings[0])
    require(.95 < start_open <= 1., "完整任务的首帧不是张开状态，请核对示教。")
    direction = task.info["direction"]
    start, goal = direction.split("_to_")
    at_grasp, rotate = timing["grasp_index"], timing["rotation_start"]
    ctl = c.ur.rtde_c
    prefix = "free_" if dynamic_free else "fused_"
    folder = Path(root)/datetime.now().strftime(prefix+"%Y%m%d_%H%M%S_%f")
    meta = dict(mode="fused", direction=direction, start_state=start, target_state=goal, source=str(task.path), sha256=task.sha,
                fixture=c.fixture_id, ip=c.ur.ip, task=task.info, playback=timing, result="未完成", sent=0,
                phases={"-2":"open_in_place","-1":"moveJ","0":"grasp","1":start+"_check","2":"rotation","3":"end"},
                wrench_order="Fx Fy Fz (N), Mx My Mz (Nm)")
    rotation_end = timing.get("rotation_end",len(q)-1)
    depart = timing.get("retreat_start")
    if auto:
        meta.update(mode="autonomous_v2_5", experiment_type="dynamic_free" if dynamic_free else "contact",
                    completed=False, zero_requested=bool(zero_ft))
        meta["phases"].update({"3":"settle","4":"release","5":"retreat"})
    rows = []
    if logging:
        folder.mkdir(parents=True,exist_ok=False)
        save(folder,meta,rows)
        send(("folder",str(folder)))
    success = False
    moving = None
    started = time.monotonic()
    last = None
    since = None
    fresh = started

    def guard():
        if stop.is_set() or c.halt.is_set():
            raise InterruptedError("已请求停止，不再执行后续阶段。")
        require(c.ready(c.dashboard.fresh()),"Dashboard 或 RTDE 失效。")

    def capture(phase,i):
        nonlocal last,fresh,since
        guard()
        sample = follow.read() if follow else read_sample(c)
        stamp, actual, qd, pose, wrench, opening = sample
        now = time.monotonic()
        if last is not None:
            require(now-fresh < .12 and 0 <= stamp-last < .12, "控制器反馈超时或时间戳异常。")
        new_frame = stamp != last
        if new_frame:
            last,fresh = stamp,now
            if logging:
                row = dict(host_s=now-started,robot_s=stamp,phase=phase,index=i,
                           reference_s=a["time_s"][i],theta_ref_rad=a["theta_rad"][i],
                           q_target_rad=q[i],q_rad=actual,qd_rad_s=qd,
                           tcp_target=tcp[i],tcp=pose,wrench=wrench,
                           opening_target=openings[i],opening=opening if opening is not None else np.nan)
                row.update(multi.supplement(getattr(c.ur, "rtde_r", None), stamp))
                rows.append(row)
                send(("sample",row))
        require(valid_opening(opening), "夹爪反馈无效或已过期，请检查夹爪连接。")
        # 移入期间保持张开。只在夹持后的旋转及终点使用双向偏差。
        if phase == -1:
            require(opening >= start_open - START_TOL,
                    f"移入时夹爪开度下降，实际 {opening:.4f}，起点目标 {start_open:.4f}。")
        if phase in (2,3):
            require(abs(opening-openings[i]) <= .02,
                    f"夹爪开度偏差过大，实际 {opening:.3f}，参考 {openings[i]:.3f}。")
        if phase == 5:
            require(time.monotonic()-c.gripper.last_feedback_time < .25, "撤离时夹爪反馈停滞。")
            require(opening >= OPEN_MIN and abs(opening-openings[i]) <= .02,
                    "撤离时夹爪开度不足。")
        if phase in (0,2,5) and new_frame:
            since = check_tracking(q,tcp,i,{0:0,2:rotate,5:depart}[phase],
                                   actual,pose,stamp,since,send)
        elif phase in (1,3,4):
            since = None
            mm,deg = deviation(pose,pose_matrix(tcp[i]))
            require(max(abs(actual-q[i])) < .025 and mm < 6 and deg < 2,
                    f"停稳时偏差过大，TCP {mm:.2f} mm / {deg:.2f}°。")
        return sample

    def prepare_gripper(first):
        def stationary_start(s):
            require(max(abs(s[1]-first[1])) < .005 and max(abs(s[2])) < .005,
                    "起步准备期间机械臂位姿已变化。")
            require(ctl.getAsyncOperationProgress() < 0, "存在其他异步运动。")

        # Re-read after controller checks. Never open on an old or changed confirmation.
        sample = capture(-2 if confirmed_empty_opening is not None else -1, 0)
        stationary_start(sample)
        actual = sample[5]
        if actual >= start_open - START_TOL:
            return sample
        require(valid_opening(confirmed_empty_opening)
                and abs(actual - confirmed_empty_opening) <= START_TOL,
                f"夹爪开度已变化，当前 {actual:.4f}，请重新确认空载和张开空间。")
        send(("status", f"机械臂保持静止，空载夹爪原地张开 {actual:.4f} → {start_open:.4f}。"))
        guard()
        issued = time.monotonic()
        require(c.gripper.command_opening(start_open), "夹爪张开指令失败，未启动机械臂。")
        meta["start_open_command"] = start_open
        stable = None
        while True:
            stop.wait(.01)
            sample = capture(-2, 0)
            stationary_start(sample)
            actual = sample[5]
            feedback_time = c.gripper.last_feedback_time
            require(time.monotonic() - issued < GRIPPER_FEEDBACK_TIMEOUT_S,
                    f"夹爪张开超时，实际 {actual:.4f}，目标 {start_open:.4f}。未启动机械臂。")
            if actual >= start_open - START_TOL and feedback_time > issued:
                if stable is None:
                    stable = feedback_time
                elif feedback_time - stable >= .10:
                    send(("status", f"夹爪已张开，实际 {actual:.4f}。"))
                    return sample
            else:
                stable = None

    def stop_motion():
        nonlocal moving
        kind, moving = moving, None
        try:
            if kind=="moveJ":
                ctl.stopJ()
            elif kind=="servo":
                require(ctl.servoStop(),"servoStop 未确认。")
        except Exception as exc:
            c.request_stop()
            raise RuntimeError(f"停止未确认，请立即检查现场：{exc}") from exc

    def stationary(sample,i):
        _,actual,qd,pose,_,_ = sample
        mm,deg = deviation(pose,pose_matrix(tcp[i]))
        return (max(abs(actual-q[i])) < .005 and max(abs(qd)) < .005
                and mm <= 1 and deg <= .5)

    def stream(first,end,phase):
        nonlocal moving
        prev = time.monotonic()
        opening_sent = None
        interval = max(1,round(GRIPPER_TARGET_PERIOD_S/DT))
        for i in range(first,end):
            tick = ctl.initPeriod()
            capture(phase,i)
            now = time.monotonic()
            require(now-prev < .04, "伺服周期超时。")
            prev = now
            guard()
            if follow:
                follow.step(i, openings[i])
                guard()
            if phase==0 and (i%interval==0 or i==at_grasp):
                target = float(openings[i])
                if target != opening_sent or i==at_grasp:
                    require(c.gripper.command_opening(target),"夹爪指令失败。")
                    opening_sent = target
            guard()
            moving = "servo"
            require(c.ur.servo_j(q[i].tolist(),DT),"UR 伺服指令未确认。")
            meta["sent"] += 1
            ctl.waitPeriod(tick)
        stop_motion()

    def release_in_place():
        # UR servoStop was confirmed at the rotation endpoint. No move/servo commands
        # until the final gripper target has fresh, stable opening feedback.
        send(("status","旋转结束，机械臂原位保持，按示教开度松爪…"))
        if follow:
            follow.settle(capture,3,rotation_end)
        baseline = capture(3,rotation_end)
        require(stationary(baseline,rotation_end),"松爪前未对齐旋转终点。")
        last_sent = float(openings[rotation_end])
        issued = None
        def sample_open(i):
            s = capture(4,i)
            mm,deg = deviation(s[3],pose_matrix(baseline[3]))
            require(mm < 1 and deg < .5 and max(abs(s[1]-baseline[1])) < .005
                    and max(abs(s[2])) < .01,"原位松爪期间机械臂发生偏移，已取消撤离。")
            return s
        for i in range(timing["release_start"], depart):
            tick = ctl.initPeriod()
            sample_open(i)
            target = float(openings[i])
            if target != last_sent:
                guard()
                require(c.gripper.command_opening(target),"松爪指令失败，取消撤离。")
                issued = time.monotonic()
                last_sent = target
            if follow:
                follow.step(i,target)
            ctl.waitPeriod(tick)
        require(issued is not None and last_sent >= .99,"松爪目标未发送。")
        stable = None
        while True:
            s = sample_open(depart-1)
            if follow:
                follow.master_sample("PV")
            stamp = c.gripper.last_feedback_time
            require(time.monotonic()-issued < GRIPPER_FEEDBACK_TIMEOUT_S,
                    f"开度反馈未稳定，实际 {s[5]:.4f}，已取消撤离。")
            if stamp > issued and s[5] >= OPEN_MIN and abs(s[5]-last_sent) <= .02:
                if stable is None:
                    stable = stamp
                elif stamp-stable >= .15:
                    break
            else:
                stable = None
            stop.wait(.01)
        if follow:
            def during_settle(phase, i):
                s = sample_open(i)
                require(s[5] >= OPEN_MIN and abs(s[5]-last_sent) <= .02, "主端对齐时夹爪开度变化。")
                return s
            follow.settle(during_settle,4,depart-1)
        s = sample_open(depart-1)
        require(s[5] >= OPEN_MIN and abs(s[5]-last_sent) <= .02,"撤离前夹爪开度变化。")
        meta["release_feedback"] = float(s[5])

    def withdraw():
        release_in_place()
        guard()
        send(("status",f"开度反馈已稳定，正在按示教路径撤离（{retreat_percent}%）…"))
        stream(depart,len(q),5)
        deadline = time.monotonic()+3
        stable = None
        while True:
            s = capture(5,len(q)-1)
            if stationary(s,len(q)-1):
                stable = s[0] if stable is None else stable
                if s[0]-stable >= .25:
                    break
            else:
                stable = None
            require(time.monotonic()<deadline,"撤离终点偏差过大或未停稳。")
            stop.wait(.01)
        if follow:
            s = follow.settle(capture,5,len(q)-1)
        require(stationary(s,len(q)-1),"撤离终点偏离。")
        meta["retreat_end_mm"],meta["retreat_end_deg"] = deviation(s[3],pose_matrix(tcp[-1]))
        meta["result"] = f"{start} → {goal} 任务回放完成，夹爪张开，已到撤离示教终点。请核实手柄状态。"

    try:
        c.check_motion()
        guard()
        first = read_sample(c)
        require(valid_opening(first[5]), "夹爪反馈无效或已过期，请检查连接。未启动机械臂。")
        meta.update(initial_opening=float(first[5]), start_opening_target=start_open)
        send(("status", f"夹爪当前开度 {first[5]:.4f}，示教起始开度 {start_open:.4f}。"))
        if first[5] < start_open - START_TOL:
            require(valid_opening(confirmed_empty_opening)
                    and abs(first[5] - confirmed_empty_opening) <= START_TOL,
                    f"夹爪尚未张开，实际 {first[5]:.4f}，目标 {start_open:.4f}。请重新确认空载和张开空间。")
        require(max(abs(first[2])) < .005, "机械臂尚未静止。")
        # 在本地核对所有关节参考。只向控制器核对各阶段目标，不沿路径逐点往返。
        validate_joint_path(q)
        goals = [("移入起点",q[0]), ("夹持点",q[at_grasp]), ("旋转终点",q[rotation_end])]
        if auto:
            goals.append(("撤离终点",q[-1]))
        meta.update(limit_checks=len(goals), local_joint_points=len(q), limit_mode="motion_goals")
        for name, target in goals:
            guard()
            require(ctl.isJointsWithinSafetyLimits(target.tolist()), f"{name}超出控制器限位。")
        guard()
        c.check_motion()
        meta["precheck_s"] = time.monotonic()-started
        send(("status",f"预检完成，用时 {meta['precheck_s']:.2f} 秒。"))
        if logging:
            multi.tool_info(meta, getattr(c.ur, "rtde_r", None), ctl)
            if dynamic_free and zero_reference:
                status = multi.compare_value(zero_reference["offset"],meta["tcp_offset_m_rad"])
                meta["zero_reference"] = dict(zero_reference, tcp_check=status)
                send(("status", "清零参考 · TCP 偏置"+status+"，实验对照信息已记录。"))
            guard()
            c.check_motion()
        if logging and zero_ft:
            from handle_ft_zero import zero_before_recording
            meta["ft_zero"] = zero_before_recording(c, stop, lambda msg: send(("status", msg)))
            save(folder, meta, rows)
            guard()
        if follow:
            follow.begin(task, q, openings, logging, meta, folder)
        sample = prepare_gripper(first)
        meta["entry_opening"] = float(sample[5])
        guard()
        c.preparation_done=False
        if max(abs(sample[1]-q[0]))>.001:
            send(("status","移至示教起点，保持夹爪张开"))
            moving = "moveJ"
            require(c.ur.move_j_async(q[0].tolist()), "未确认起点移动。")
        deadline=time.monotonic()+60
        stable=None
        while True:
            sample=capture(-1,0)
            if ctl.getAsyncOperationProgress()<0 and stationary(sample,0):
                stable = sample[0] if stable is None else stable
                if sample[0]-stable >= .25:
                    moving=None
                    break
            else:
                stable=None
            require(time.monotonic()<deadline,"无法确认示教起点，请核对 TCP 和实际关节。")
            stop.wait(.01)

        if follow:
            follow.align(capture, stationary, openings[0])
        send(("status","正在按示教原速接近并夹持…"))
        stream(0,at_grasp+1,0)
        send(("status",f"{start} 位复核关节、TCP、静止状态和夹爪开度…"))
        deadline=time.monotonic()+3
        stable=None
        while True:
            sample=capture(1,at_grasp)
            if stationary(sample,at_grasp) and abs(sample[5]-openings[at_grasp]) <= .02:
                stable = sample[0] if stable is None else stable
                if sample[0]-stable >= .6:
                    break
            else:
                stable=None
            require(time.monotonic()<deadline,
                    f"{start} 位未稳定，已取消旋转。夹爪开度实际 {sample[5]:.3f}，目标 {openings[at_grasp]:.3f}。")
            stop.wait(.01)
        if follow:
            sample = follow.settle(capture, 1, at_grasp)
        assess(c,task.rotation,sample,True)
        guard()
        send(("status",f"{start} 位数值检查通过，正在执行 {start} → {goal} 旋转（{rotation_percent}%）…"))
        stream(rotate,rotation_end+1,2)
        deadline=time.monotonic()+.5
        while time.monotonic()<deadline:
            sample=capture(3,rotation_end)
            stop.wait(.01)
        mm,deg=deviation(sample[3],pose_matrix(tcp[rotation_end]))
        meta.update(end_mm=float(mm),end_deg=float(deg))
        require(mm<=2 and deg<=1 and max(abs(sample[2]))<.005 and
                max(abs(sample[1]-q[rotation_end]))<.01,"终点跟踪或静止检查失败。")
        guard()
        if auto:
            withdraw()
        else:
            meta["result"]=f"到达预测 {goal} 位，保持夹持，请现场核实机构状态。"
        if not auto and follow and follow.wait_operator(capture, len(q)-1, tcp[-1], q[-1]):
            result = ("撤离轨迹已保存" if follow.record_trajectory else
                      "撤离段仅保存多源力觉" if logging else "未记录撤离数据")
            meta["result"] = f"人工遥操作已停止，{result}。"
        if dynamic_free:
            meta["result"] = f"{start} → {goal} 动态空载回放完成，请核实全程无接触。"
        success = True
        return True
    except InterruptedError as exc:
        meta["result"]=str(exc)
        return False
    except Exception as exc:
        meta["result"]=str(exc)
        meta["failed"]=True
        raise
    finally:
        try:
            try:
                stop_motion()
            finally:
                if follow:
                    follow.close(success)
        except Exception as exc:
            meta["result"]=str(exc)
            meta["failed"]=True
            raise
        finally:
            if logging:
                if auto:
                    meta["completed"] = bool(success and not meta.get("failed"))
                save(folder,meta,rows)
            if not meta.get("failed"):
                send(("result",meta["result"]))
