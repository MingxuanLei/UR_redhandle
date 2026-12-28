"""V2.4. A single fifth-tab worker owns replay, operator handover and retreat."""
from datetime import datetime
from pathlib import Path
import threading
import time

import numpy as np
import handle_multisource as multi

import ur_pv as pv
from handle_trial import require, deviation, pose_matrix, read_live_sample

RETREATS = Path(__file__).resolve().parent / "retreat_records"


def relative_opening(tool, origin, held):
    """Anchor at the final command. Map both remaining strokes to the end stops."""
    x = pv.TeleopCoordinator.tool7_to_opening(tool)
    x0 = pv.TeleopCoordinator.tool7_to_opening(origin)
    if x == x0:
        return held
    if x > x0:
        return held + (x - x0) * (1 - held) / (1 - x0)
    return held * x / x0


class FollowSession:
    def __init__(self, c, stop, send, params, directory=RETREATS):
        self.c, self.master, self.stop, self.send = c, c.master, stop, send
        self.velocity, self.kp, self.kd = params
        self.directory = Path(directory)
        self.record_trajectory = True  # UI sets the final choice before signalling take.
        self.take = threading.Event()
        self.finish = threading.Event()
        self.stage = "prepare"
        self.owned = self.engaged = False
        self.counts = None
        self.frames = []
        self.extra = []
        self.saved = None

    def status(self, stage, text):
        self.stage = stage
        self.send(("status", text))

    def guard(self):
        c = self.c
        if self.stop.is_set() or c.halt.is_set() or c.teleop_stop_event.is_set():
            raise InterruptedError("已停止，本次不再自动进入下一阶段。")
        require(self.owned and c.replay_owner is threading.current_thread()
                and c.control_mode is self.mode and c.ready(c.dashboard.fresh())
                and c.session_ok and not c.saving, "主从控制权或会话失效。")

    def master_sample(self, mode=None):
        m = self.master
        snap = m.get_motor_snapshot()
        require(m.initialized and snap and len(snap)==7 and
                all(x["enable"] and x["err"]=="使能" and x["recv"]>0 for x in snap),
                "主端未初始化、失能或电机故障。")
        require(snap[6]["mode"]=="MIT" and (not mode or all(
            x["mode"]==mode for x in snap[:6])), "主端电机模式不一致。")
        counts = np.array([x["recv"] for x in snap])
        now = time.monotonic()
        if self.counts is None:
            self.changed = np.full(7, now, dtype=float)
        else:
            self.changed[counts != self.counts] = now
            require(now-self.changed.min() < .15, "主端 CAN 反馈停滞。")
        self.counts = counts
        q = np.asarray(m.get_dh_q(), dtype=float)
        tool = m.get_tool_position()
        require(q.shape==(6,) and np.isfinite(q).all() and tool is not None and
                pv.TOOL7_INPUT_MIN_GUARD <= tool <= pv.TOOL7_INPUT_MAX_GUARD,
                "主端关节角或第七轴反馈无效。")
        return q, float(tool)

    def begin(self, task, q, openings, logging, meta, log_folder):
        c = self.c
        require(not c.demo and not c.active and not c.saving and not c.halt.is_set(),
                "不能获取主从回放控制权。")
        require(.05 <= self.velocity <= pv.REPLAY_MASTER_PV_VEL_MAX
                and 0 < self.kp <= 500 and 0 <= self.kd <= 5,
                "请检查主端 PV 跟随上限和首页 M7 跟随参数。")
        self.task, self.logging, self.meta = task, logging, meta
        self.held = float(openings[-1])
        self.direction = task.info["direction"]
        # Anchor the continuous branch at the pose used for normal PV preparation.
        self.targets = np.unwrap(q, axis=0)
        self.targets += np.asarray(c.ur_q_to_master_equivalent(q[0])) - q[0]
        require(np.isfinite(self.targets).all() and self.targets.min() >= pv.MASTER_DH_MIN
                and self.targets.max() <= pv.MASTER_DH_MAX
                and np.max(abs(np.diff(self.targets,axis=0))) <= pv.REPLAY_MAX_FOLLOW_STEP,
                "主端轨迹超出工作区或关节跳变，取消主从回放。")
        # DH to motor is affine per joint. Check both extrema before moving.
        for point in (self.targets.min(axis=0), self.targets.max(axis=0)):
            require(self.master._dh_to_motor_targets_for_mit(point) is not None,
                    "主端电机目标超出编码范围。")
        self.log_folder = log_folder
        with c.control_lock:
            require(not c.active and not c.halt.is_set(), "无法取得控制权。")
            c.teleop_stop_event.clear()
            c.replay_owner = threading.current_thread()
            c.control_mode = self.mode = pv.ControlMode.REPLAY
            c.replay_running = self.owned = True
        meta.update(master_pv=True, pv_velocity=self.velocity, m7_kp=self.kp, m7_kd=self.kd)
        self.guard()
        self.master_sample()
        old = self.counts
        while np.any(self.counts == old):
            self.stop.wait(.01)
            self.guard()
            self.master_sample()

    def read(self):
        self.guard()
        if self.stage=="prepare":
            self.master_sample()
        return read_live_sample(self.c)

    def align(self, capture, stationary, opening):
        self.status("align", "从端已到起点，主端 PV 对齐中，请勿触碰主端。")
        self.guard()
        current, _ = self.master_sample()
        require(max(abs(current-self.targets[0])) <= np.pi, "主端与起点跨越关节分支，请先核实主端构型。")
        self.engaged = True
        first = self.targets[0].tolist()
        require(self.master.set_pv_target_dh(first, pv.PREP_PV_VEL_DEFAULT), "主端起点对齐失败。")
        deadline = time.monotonic()+pv.REPLAY_MASTER_ALIGN_TIMEOUT_S
        stable = None
        while True:
            s = capture(-1, 0)
            q, _ = self.master_sample("PV")
            require(stationary(s, 0), "主端对齐期间从端偏离起点。")
            if np.max(abs(q-self.targets[0])) <= pv.REPLAY_MASTER_ALIGN_TOL:
                stable = s[0] if stable is None else stable
                if s[0]-stable >= pv.REPLAY_MASTER_ALIGN_STABLE_S:
                    break
            else:
                stable = None
            require(time.monotonic()<deadline, "主端 PV 对齐超时。")
            self.stop.wait(.01)
        self.guard()
        require(self.master.enable_pv_replay_follow(first, float(opening), self.velocity,
                                                    self.kp, self.kd), "主端 PV 跟随启动失败。")
        self.settle(capture, -1, 0)
        self.stage = "follow"

    def step(self, i, opening):
        self.guard()
        qm, _ = self.master_sample("PV")
        target = self.targets[i]
        # Pre-command feedback is diagnostic only. Check alignment at the stationary handoffs.
        raw = np.abs(target - qm)
        peak = float(raw.max())
        if peak > self.meta.get("pv_peak_gap_rad", 0.):
            self.meta.update(pv_peak_gap_rad=peak, pv_peak_joint=int(raw.argmax())+1,
                             pv_peak_index=i)
        self.guard()
        require(self.master.update_pv_replay_target(target.tolist(),float(opening)),
                "主端 PV 目标更新失败。")

    def aligned(self, s, mode, tolerance=pv.PREP_TOL_DEFAULT):
        q, tool = self.master_sample(mode)
        gap = max(abs(np.asarray(self.c.joint_error(q, s[1]))))
        ok = (gap <= tolerance and abs(s[5]-pv.TeleopCoordinator.tool7_to_opening(tool)) <= .05
              and max(abs(s[2])) < .005)
        return ok, q, tool

    def settle(self, capture, phase, index):
        tolerance = pv.REPLAY_MASTER_ALIGN_TOL if phase == -1 else pv.PREP_TOL_DEFAULT
        deadline = time.monotonic()+5
        stable = None
        while True:
            s = capture(phase, index)
            if self.aligned(s, "PV", tolerance)[0]:
                stable = s[0] if stable is None else stable
                if s[0]-stable >= .2:
                    return s
            else:
                stable = None
            require(time.monotonic()<deadline, "主从或 M7 未对齐，取消继续执行。")
            self.stop.wait(.01)

    def wait_operator(self, capture, index, tcp, q):
        goal = pose_matrix(tcp)
        def at_end(s):
            mm, deg = deviation(s[3], goal)
            require(mm<=2 and deg<=1 and max(abs(s[2]))<.005 and max(abs(s[1]-q))<.01
                    and abs(s[5]-self.held)<=.02, "交接期间从端位姿或开度变化。")
        s = self.settle(capture, 3, index)
        at_end(s)
        self.status("waiting", "已到终点并保持夹持。核实机构状态，扶稳主端后点击接管，或结束跟随。")
        while True:
            s = capture(3, index)
            at_end(s)
            require(self.aligned(s, "PV")[0], "等待接管时主从偏离。")
            if self.finish.is_set():
                return False
            if self.take.is_set():
                break
            self.stop.wait(.02)
        self.meta["record_retreat_trajectory"] = self.record_trajectory
        self.status("handover", "正在切换重力补偿，保持主端和第七轴静止。")
        self.guard()
        c = self.c
        c._set_control_mode(pv.ControlMode.TAKEOVER)
        self.mode = pv.ControlMode.TAKEOVER
        require(self.master.switch_to_mit_gravity(), "主端 MIT 重力补偿切换失败。")
        # Do not reuse feedback cached before the mode change.
        deadline = time.monotonic()+.5
        counts = self.counts
        while True:
            self.guard()
            post = self.read()
            require(post[5] is not None and np.isfinite(post[5]), "交接时夹爪反馈失效。")
            at_end(post)
            ok, qm, tool = self.aligned(post, "MIT")
            require(ok, "交接时主从或 M7 已偏离。")
            require(time.monotonic()<deadline, "交接后缺少新反馈。")
            if post[0]>s[0] and np.all(self.counts!=counts):
                break
            self.stop.wait(.005)
        self.guard()
        self.start_manual(post, qm, tool)
        return True

    def start_manual(self, sample, qm, tool):
        c = self.c
        ctl = c.ur.rtde_c
        with c.control_lock:
            self.guard()
            c.replay_running = False
            c.control_mode = self.mode = pv.ControlMode.TELEOP
            c.teleop_running = True
        self.started = datetime.now().astimezone()
        start = last = fresh = time.monotonic()
        stamp = sample[0]
        ref, prev = sample[1].copy(), qm
        filtered = sent = self.held
        next_open = start
        s, master, pos = sample, qm, tool
        first = True  # Feedback updates and stop requests must also work without recording.
        try:
            while True:
                tick = ctl.initPeriod()
                self.guard()
                if self.finish.is_set() and not first:
                    break
                now = time.monotonic()
                require(now-last < .04, "撤离遥操作伺服周期超时。")
                last = now
                if not first:
                    s = self.read()
                    master, pos = self.master_sample("MIT")
                require(0 <= s[0]-stamp < .12 and now-fresh < .12, "撤离时控制器反馈超时。")
                if s[0]!=stamp:
                    fresh, stamp = now, s[0]
                require(s[5] is not None and np.isfinite(s[5]), "撤离时夹爪反馈失效。")
                step = np.asarray(c.joint_error(prev, master))
                require(np.isfinite(step).all() and max(abs(step)) <= pv.TELEOP_MAX_MASTER_STEP,
                        "撤离时主端关节跳变。")
                ref = ref + step
                prev = master
                raw = relative_opening(pos, tool, self.held)
                filtered += pv.GRIPPER_FILTER_ALPHA*(raw-filtered)
                self.guard()
                require(c._send_teleop_servo_j(ref.tolist()), "撤离遥操作伺服指令失败。")
                if now >= next_open and abs(filtered-sent)>=pv.GRIPPER_SEND_DEADBAND:
                    self.guard()
                    require(c.gripper.command_opening(filtered), "撤离遥操作夹爪指令失败。")
                    sent = filtered
                    next_open = now + pv.GRIPPER_TARGET_PERIOD_S
                c.latest_tool_raw_opening, c.latest_tool_filtered_opening = raw, filtered
                if self.record_trajectory:
                    self.frames.append((now-start, now, stamp, s[1], s[2], s[3], s[5],
                                        master, pos, ref, sent, s[4] if self.logging else None))
                elif self.logging:
                    self.frames.append((now-start, now, stamp, s[4]))
                if self.logging:
                    self.extra.append(multi.supplement(getattr(c.ur, "rtde_r", None), stamp))
                if first:
                    first = False
                    mode = ("正在记录撤离轨迹" if self.record_trajectory else
                            "仅记录多源力觉" if self.logging else "本次不记录")
                    self.status("manual", f"已接管，{mode}。用 M7 人工松爪，确认脱离后撤离，停稳后停止遥操作。")
                if len(self.frames)%25==1:
                    self.send(("retreat_count",len(self.frames)))
                ctl.waitPeriod(tick)
        finally:
            try:
                require(ctl.servoStop(), "撤离遥操作 servoStop 未确认，请检查现场。")
            except Exception:
                c.request_stop()
                raise
            finally:
                c.teleop_running = False

    def close(self, success):
        if not self.owned:
            return
        c = self.c
        held = not self.engaged
        self.stage = "closing"
        try:
            if self.engaged:
                self.master.disable_pv_replay_follow()
                held = self.master.hold_current_in_pv(pv.PREP_PV_VEL_DEFAULT)
                require(held, "主端保持位置未确认，请检查现场。")
        finally:
            if not held:
                c.request_stop()
            with c.control_lock:
                c.teleop_running = c.replay_running = False
                c.control_mode = pv.ControlMode.IDLE
                c.replay_owner = None
                self.owned = False
            self.stage = "done"
            if self.frames:
                complete = (success and held and self.finish.is_set() and not self.stop.is_set()
                            and not c.halt.is_set() and self.frames[-1][2] > self.frames[0][2])
                if self.record_trajectory:
                    self.persist(complete)
                else:
                    self.persist_wrench(complete)
                require(not success or complete, "记录过短或已中断，已另存为中断记录。")

    def force_columns(self):
        if not self.extra or len(self.extra) != len(self.frames):
            return {}
        return {key: np.asarray([v[key] for v in self.extra]) for key in multi.SOURCES}

    def persist_wrench(self, complete):
        # Never include arm, TCP, M7 or gripper trajectories in a wrench-only record.
        path = self.log_folder / "retreat_wrench.npz"
        t, host, robot, force = map(np.asarray, zip(*self.frames))
        with path.open("xb") as out:
            np.savez_compressed(out, record_type="retreat_wrench", executable=False,
                interrupted=not complete, direction=self.direction, timestamp=t,
                host_monotonic_s=host, robot_timestamp_s=robot, actual_tcp_force=force,
                new_robot_frame=np.r_[True, np.diff(robot)>0], **self.force_columns())
        self.meta.update(retreat_wrench=str(path), retreat_wrench_frames=len(t),
                         interrupted=not complete)
        self.frames.clear()
        self.send(("wrench_saved",str(path)))

    def persist(self, complete):
        self.directory.mkdir(exist_ok=True, parents=True)
        keys = ("timestamp","host_monotonic_s","robot_timestamp_s","ur_q","actual_qd",
                "actual_tcp_pose","gripper_open","master_q","tool7_pos","ur_target_q",
                "gripper_target_open","actual_tcp_force")
        data = {key: np.asarray(col) for key,col in zip(keys,zip(*self.frames))
                if key != "actual_tcp_force" or self.logging}
        if self.logging:
            data.update(self.force_columns())
        tag = "" if complete else "interrupted_"
        name = self.started.strftime(f"retreat_{tag}{self.direction}_%Y%m%d_%H%M%S_%f.npz")
        path = self.directory / name
        with path.open("xb") as out:
            np.savez_compressed(out, **data, record_type="retreat", executable=False,
                interrupted=not complete, direction=self.direction,
                fixture_id=self.c.fixture_id, robot_ip=self.c.ur.ip,
                started_at=self.started.isoformat(), source_task=str(self.task.path),
                source_task_sha256=self.task.sha, handover_q=data["ur_q"][0],
                handover_tcp=data["actual_tcp_pose"][0], handover_opening=data["gripper_open"][0],
                sync_valid=np.isfinite(data["actual_tcp_pose"]).all(axis=1),
                new_robot_frame=np.r_[True, np.diff(data["robot_timestamp_s"])>0],
                record_wrench=self.logging)
        self.saved = path
        self.meta.update(retreat=str(path), retreat_frames=len(self.frames), interrupted=not complete)
        self.frames.clear()
        self.send(("retreat_saved",str(path)))
