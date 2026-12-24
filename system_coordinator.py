"""集成版会话与设备互锁。运动算法由 ur_pv 提供。"""
import math
import threading
import time
import numpy as np

from ur_dashboard import DashboardWorker, DashboardError
from ur_pv import (TeleopCoordinator, ControlMode, MasterArmController,
                   UR5eController, PREP_STABLE_TIME_S)


class StopEvent(threading.Event):
    """接管会清除普通停止位，但不能清除全局停止请求。"""

    def __init__(self, halt):
        super().__init__()
        self.halt = halt

    def is_set(self):
        return self.halt.is_set() or super().is_set()


class SessionArm(UR5eController):
    def __init__(self, halt):
        super().__init__()
        self.halt = halt

    def connect_rtde(self, ip=None):
        # PySide6 在二级子类上可能将 connect 解析为 QObject.connect。
        return UR5eController.connect(self, ip)

    def disconnect_rtde(self):
        """仅关闭传输通道。release 已处理运动停止，stopScript 后不能再发 servoStop。"""
        with self.lock:
            errors = []
            for name, interface in (("Control", self.rtde_c), ("Receive", self.rtde_r)):
                if interface is not None:
                    try:
                        interface.disconnect()
                    except Exception as exc:
                        errors.append(f"{name}: {exc}")
            self.rtde_c = self.rtde_r = None
            self.connected = False
            if errors:
                raise RuntimeError("RTDE 断开异常 " + " / ".join(errors))
            self.log("[UR] RTDE 已断开")

    def move_j_async(self, *args, **kwargs):
        return not self.halt.is_set() and super().move_j_async(*args, **kwargs)

    def servo_j(self, q, dt):
        return not self.halt.is_set() and super().servo_j(q, dt)

    def finish_script(self):
        # 只通过本次连接的 RTDE Control 结束脚本。下电前还要独立查询 Dashboard。
        control, receive = self.rtde_c, self.rtde_r
        deadline = time.monotonic() + 4
        stable = None
        previous = receive.getTimestamp()
        while time.monotonic() < deadline:
            time.sleep(0.04)
            if not (receive.isConnected() and control.isConnected()):
                raise RuntimeError("RTDE 已断开，无法确认停止")
            stamp = receive.getTimestamp()
            speeds = receive.getActualQd()
            if (stamp > previous and len(speeds) == 6 and
                    all(math.isfinite(v) and abs(v) < 0.005 for v in speeds)):
                stable = stable or time.monotonic()
                if time.monotonic() - stable >= 0.3:
                    if control.isProgramRunning():
                        control.stopScript()
                    return
            else:
                stable = None
            previous = stamp
        raise RuntimeError("未收到连续静止反馈")


class SessionMaster(MasterArmController):
    def __init__(self, halt):
        super().__init__()
        self.halt = halt

    def set_pv_target_dh(self, *args, **kwargs):
        return not self.halt.is_set() and super().set_pv_target_dh(*args, **kwargs)

    def hold_current_in_pv(self, vel=0.30):
        q = self.get_dh_q()
        return q is not None and super().set_pv_target_dh(q, vel)


class SystemCoordinator(TeleopCoordinator):
    def __init__(self, args):
        super().__init__()
        self.demo = args.demo
        self.halt = threading.Event()
        self.teleop_stop_event = StopEvent(self.halt)
        self.replay_stop_event = StopEvent(self.halt)
        self.master = SessionMaster(self.halt)
        self.ur = SessionArm(self.halt)
        for device in (self.master, self.ur):
            device.log_signal.connect(self.log_signal.emit)
        self.dashboard = DashboardWorker(args, lambda msg: self.log("[Dashboard] " + msg))
        self.replay_owner = None
        self.detector_owner = None
        self.session_ok = False
        self.last_stamp = None
        self.last_update = 0.0
        self.dashboard.start()

    @property
    def active(self):
        return (self.teleop_running or self.replay_running or self.recording or
                self.control_mode != ControlMode.IDLE or any(
                    th and th.is_alive() for th in (self.replay_owner, self.teleop_thread,
                                                    self.replay_thread, self.detector_owner)))

    @property
    def devices(self):
        return self.master.initialized or self.ur.connected or self.gripper.connected or self.active

    def ready(self, status, connecting=False):
        return bool(not self.demo and not self.halt.is_set() and status and status.remote
                    and status.safety == "NORMAL" and status.mode == "RUNNING"
                    and (not status.program_running if connecting else
                         self.ur.connected and self.session_ok and status.program_running))

    def check_motion(self, connecting=False):
        status = self.dashboard.submit("status").result()
        if not self.ready(status, connecting):
            raise DashboardError("请检查远程模式、安全状态、RTDE 会话及运行程序来源")

    def receive_ok(self):
        try:
            r = self.ur.rtde_r
            if not r.isConnected():
                return False
            stamp = r.getTimestamp()
            if self.last_stamp is None or stamp > self.last_stamp:
                self.last_stamp = stamp
                self.last_update = time.monotonic()
            return time.monotonic() - self.last_update < 1.0
        except Exception:
            return False

    def connect_arm(self, host):
        if self.ur.connected or self.demo:
            return False
        self.check_motion(connecting=True)
        if not self.ur.connect_rtde(host):
            return False
        self.last_stamp = None
        self.session_ok = False
        try:
            # 两个通道的程序状态可能短暂不同步。只轮询状态，不重建控制连接。
            deadline = time.monotonic() + 2
            while not self.halt.is_set():
                status = self.dashboard.submit("status").result()
                if not status.remote or status.safety != "NORMAL" or status.mode != "RUNNING":
                    raise DashboardError("连接期间机器人状态变化，请检查示教器")
                if self.ur.rtde_c.isProgramRunning() and status.program_running:
                    if self.halt.is_set():
                        break
                    self.session_ok = True
                    return True
                if time.monotonic() >= deadline:
                    raise DashboardError("RTDE 与 Dashboard 未同时确认程序运行，请检查示教器")
                self.halt.wait(0.1)
            raise DashboardError("RTDE 连接已取消")
        except Exception:
            # 未确认控制来源时只释放网络接口，不向控制器发送停止程序指令。
            self.ur.disconnect_rtde()
            raise

    def run_preparation(self, pv_velocity, tolerance, timeout_s):
        self.preparation_done = False
        if self.active or not self.master.initialized or not self.ur.connected:
            return False
        reading = self.read_ur_configuration()
        if not reading:
            return False
        target = reading[1]
        self.state_signal.emit("主端 PV 对齐中")
        if not self.master.set_pv_target_dh(target, pv_velocity):
            return False
        deadline = time.monotonic() + timeout_s
        stable = None
        while time.monotonic() < deadline and not self.halt.wait(0.02):
            q = self.master.get_dh_q()
            if q is None or not all(abs(v) <= tolerance for v in self.joint_error(q, target)):
                stable = None
                continue
            stable = stable or time.monotonic()
            if time.monotonic() - stable >= PREP_STABLE_TIME_S:
                self.preparation_done = True
                return True
        # 停止或超时时撤销曾经发送的对齐目标。
        self.master.hold_current_in_pv()
        return False

    def start_replay(self, *args, **kwargs):
        # 原始回放循环会按帧间隔 sleep。拒绝长时间缺帧，避免停止请求长时间等待。
        if self.loaded_trajectory is not None and np.any(np.diff(self.loaded_trajectory["timestamp"]) > 1):
            self.log("[回放] 轨迹存在超过 1 秒的缺帧，请检查文件")
            return False
        return super().start_replay(*args, **kwargs)

    def _replay_loop(self, *args, **kwargs):
        # 基类在交接开始时清空 replay_thread，此处保留到线程真正退出。
        self.replay_owner = threading.current_thread()
        super()._replay_loop(*args, **kwargs)

    def _start_takeover_detector(self):
        super()._start_takeover_detector()
        self.detector_owner = self.takeover_detector_thread

    def _start_takeover_teleop_from_current(self):
        if not self.ready(self.dashboard.fresh()):
            return False
        return super()._start_takeover_teleop_from_current()

    def request_stop(self):
        self.halt.set()
        self.replay_stop_event.set()
        self.teleop_stop_event.set()
        self.takeover_detector_stop_event.set()

    @staticmethod
    def wait_for(thread):
        if thread and thread.is_alive():
            thread.join(5)
            if thread.is_alive():
                raise RuntimeError(f"{thread.name} 未退出，禁止下电，请现场检查并重试停止")

    def stop_teleop(self, hold_master=True):
        self.teleop_stop_event.set()
        self.wait_for(self.teleop_thread)
        return super().stop_teleop(hold_master)

    def stop_replay(self):
        # 回放线程的 finally 按控制权决定停止或交接，避免两线程同时写 RTDE。
        self.replay_stop_event.set()
        self.wait_for(self.replay_thread)
        self.wait_for(self.replay_owner)
        return True

    def stop_motion(self):
        self.request_stop()
        self.preparation_done = False
        self.wait_for(self.replay_thread)
        self.wait_for(self.replay_owner)
        self.wait_for(self.detector_owner)
        self.wait_for(self.teleop_thread)
        if self.recording:
            self.stop_recording(save=True)
        if self.master.initialized:
            if not self.master.hold_current_in_pv():
                self.log("[警告] 主端位置保持未确认，请立即检查现场")
        return True

    def cleanup(self):
        # 兼容原协调器的清理入口，避免基类直接调用 self.ur.disconnect()。
        return self.release()

    def release(self, power_off=False):
        self.stop_motion()
        problem = None
        if self.ur.connected:
            try:
                if not self.session_ok:
                    raise RuntimeError("RTDE 会话未确认")
                self.ur.finish_script()
            except Exception as exc:
                problem = exc
            self.session_ok = False
            try:
                self.ur.disconnect_rtde()
            except Exception as exc:
                problem = exc
        self.gripper.disconnect()
        self.master.gravity_stop_event.set()
        self.wait_for(self.master.gravity_thread)
        if self.master.can is not None:
            self.master.cleanup()
            self.master.can = None
        self.prep_target_master_q = None
        self.latest_tool_raw_opening = self.latest_tool_filtered_opening = None
        self.takeover_armed = self.takeover_triggered = False
        self.takeover_event.clear()
        self._set_control_mode(ControlMode.IDLE)
        self.halt.clear()
        if problem:
            self.log(f"[警告] RTDE 停止或断开未确认，未下电，请检查现场：{problem}")
            if power_off:
                raise RuntimeError(f"RTDE 停止未确认，未下电：{problem}")
        if power_off:
            self.dashboard.submit("power_off").result()
        return True

