"""在现有 PV 工作站上扩展示教记录。此模块不创建第二个 RTDE 会话。"""

from __future__ import annotations

import os
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PySide6.QtCore import Signal

from system_coordinator import SystemCoordinator
from ur_pv import SCRIPT_DIR, RECORD_DIR_NAME, RTDE_CONTROL_FREQUENCY_HZ, RTDE_RECEIVE_FREQUENCY_HZ

RECORDS = Path(SCRIPT_DIR) / RECORD_DIR_NAME
FIELDS = (
    "timestamp",
    "ur_q",
    "gripper_open",
    "master_q",
    "tool7_pos",
    "ur_target_q",
    "gripper_target_open",
)
NAN6 = (float("nan"),) * 6
MISSING = (float("nan"), NAN6, NAN6, NAN6, NAN6, NAN6)


def read_vector(receiver, name):
    try:
        v = tuple(float(x) for x in getattr(receiver, name)())
        if len(v) == 6:
            return v
    except Exception:
        pass
    return NAN6


def feedback(receiver, previous=None):
    """只读已连接的接收缓存。跨两个控制器时间戳的快照丢弃，避免混帧。"""
    if receiver is None:
        return MISSING
    try:
        stamp = float(receiver.getTimestamp())
        if previous is not None and stamp == previous[0]:
            return previous
        values = tuple(
            read_vector(receiver, name)
            for name in (
                "getActualQ",
                "getActualQd",
                "getActualTCPPose",
                "getActualTCPSpeed",
                "getActualTCPForce",
            )
        )
        if stamp == float(receiver.getTimestamp()):
            return (stamp, *values)
    except Exception:
        pass
    return MISSING


class HandleCoordinator(SystemCoordinator):
    saved = Signal(str, str, bool)
    save_done = Signal()

    def __init__(self, args):
        super().__init__(args)
        self.saving = False
        self.marker = None
        self.last_feedback = None
        self.kind = "ordinary"
        self.grasp_state = ""
        self.fixture_id = ""
        self.manual_offset = None

    def begin_teach(self, kind, fixture="", manual_offset=None, grasp_state=""):
        with self.record_lock:
            if (
                self.demo
                or self.saving
                or self.recording
                or self.halt.is_set()
                or kind not in ("A", "B", "ordinary")
                or grasp_state not in ("", "A", "B")
            ):
                return False
            self.kind = kind
            self.grasp_state = grasp_state
            self.fixture_id = fixture
            self.manual_offset = manual_offset
            self.marker = None
            self.last_feedback = None
            self.started = datetime.now().astimezone()
            self.source_ip = str(self.ur.ip)
            if not super().start_recording():
                return False
            self.loaded_trajectory = self.loaded_trajectory_path = None
            self.last_record_path = None
            self.log(f"[示教] {kind}" + (f" · 抓取 {grasp_state}" if grasp_state else ""))
            return True

    def mark_grasp(self):
        with self.record_lock:
            if not self.recording or self.kind == "ordinary" or not self.record_frames:
                return
            self.marker = self.record_frames[-1][0]
            self.log(f"[示教] {self.kind} 夹持标记 {self.marker:.3f} s，重复标记以最后一次为准")

    def _append_record_frame(
        self, ur_actual_q, gripper_actual_open, master_q, tool7_pos, ur_target_q, gripper_target_open
    ):
        # 保留原采样周期与原七列。附加列只读接收端缓存，不等待新帧、不访问磁盘。
        epoch = self.record_start_mono
        now = time.monotonic()
        sample = feedback(self.ur.rtde_r, self.last_feedback)
        frame = (
            now - epoch,
            list(ur_actual_q),
            gripper_actual_open,
            list(master_q),
            tool7_pos,
            list(ur_target_q),
            gripper_target_open,
            now,
            *sample,
        )
        with self.record_lock:
            if self.recording and self.record_start_mono == epoch:
                self.last_feedback = sample
                self.record_frames.append(frame)

    def stop_recording(self, save=True, *, explicit=False):
        # 原遥操作结束/异常处理也会进入这里。只允许正常点“停止记录并保存”作为绑定候选。
        with self.record_lock:
            if not self.recording:
                return False
            self.recording = False
            frames, self.record_frames = self.record_frames, []
            if not save or not frames:
                self.log("[示教] 没有可保存的数据")
                return False
            interrupted = not explicit or self.halt.is_set() or not self.teleop_running
            self.saving = True
            meta = dict(
                format_version=11,
                fixture_id=self.fixture_id,
                record_type=self.kind,
                grasp_state=self.grasp_state,
                robot_ip=self.source_ip,
                started_at=self.started.isoformat(),
                marker_s=np.nan if self.marker is None else self.marker,
                interrupted=interrupted,
                tcp_offset_m_rad=NAN6 if self.manual_offset is None else self.manual_offset,
                tcp_offset_source="unknown" if self.manual_offset is None else "operator",
                rtde_control_frequency_hz=[RTDE_CONTROL_FREQUENCY_HZ],
                rtde_receive_frequency_hz=[RTDE_RECEIVE_FREQUENCY_HZ],
            )
        threading.Thread(
            target=self._write, args=(frames, meta), name="TeachWriter", daemon=False
        ).start()
        return True

    def _write(self, frames, meta):
        kind = meta["record_type"]
        try:
            keys = (
                *FIELDS,
                "host_monotonic_s",
                "robot_timestamp_s",
                "feedback_q",
                "actual_qd",
                "actual_tcp_pose",
                "actual_tcp_speed",
                "actual_tcp_force",
            )
            arrays = {k: np.asarray(col, dtype=np.float64) for k, col in zip(keys, zip(*frames))}
            valid, reason = self._validate_trajectory_arrays(*(arrays[k] for k in FIELDS[:3]))
            if not valid:
                meta["interrupted"] = True
                self.log(f"[示教] {reason}，只保存为中断记录")
            for key in ("gripper_open", "gripper_target_open"):
                arrays[key] = arrays[key].clip(0.0, 1.0)
            arrays["sync_valid"] = (
                np.isfinite(arrays["robot_timestamp_s"])
                & np.isfinite(arrays["actual_tcp_pose"]).all(axis=1)
                & np.isclose(arrays["feedback_q"], arrays["ur_q"], rtol=0, atol=1e-7).all(axis=1)
            )
            RECORDS.mkdir(parents=True, exist_ok=True)
            tag = "interrupted_" if meta["interrupted"] else ""
            suffix = "_" + meta["grasp_state"] if meta.get("grasp_state") else ""
            path = RECORDS / f"teach_{tag}{kind}{suffix}_{datetime.now():%Y%m%d_%H%M%S_%f}.npz"
            # 独占创建，禁止覆盖原始记录。
            with path.open("xb") as f:
                np.savez_compressed(f, **arrays, **meta)
                f.flush()
                os.fsync(f.fileno())
            self.last_record_path = str(path)
            if not meta["interrupted"] and kind == "ordinary":
                self.loaded_trajectory = {key: arrays[key] for key in FIELDS}
                self.loaded_trajectory_path = str(path)
            self.log(
                f"[示教] {len(frames)} 帧，TCP 同步有效 {arrays['sync_valid'].mean():.1%}，保存至 {path}"
            )
            self.saved.emit(kind, str(path), bool(meta["interrupted"]))
        except Exception as exc:
            self.log(f"[示教] 文件保存失败，请检查磁盘或目录权限：{exc}")
        finally:
            self.saving = False
            self.save_done.emit()

    def load_trajectory(self, path):
        if self.active or self.saving:
            return False
        self.loaded_trajectory = self.loaded_trajectory_path = None
        try:
            with np.load(path, allow_pickle=False) as src:
                self.log("[回放] 请核实支架摆放、工具、TCP 和回放路径。")
                if (
                    str(src.get("record_type", "ordinary")) != "ordinary"
                    or bool(src.get("interrupted", False))
                    or "executable" in src
                ):
                    raise ValueError("夹持、规划或中断数据不能作为普通 PV 示教回放。")
        except Exception as exc:
            self.log(f"[回放] {exc}")
            return False
        return super().load_trajectory(path)
