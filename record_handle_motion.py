#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Record a D435i RGB-D sequence while a person moves the handle by hand.

Each take saves lossless color/Z16 NPZs plus RGB and false-color depth MP4s.
Keep the camera and fixture stationary during each take. By default, read UR
states via RTDE (receive only). Use --camera-only for offline RGB-D capture.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import csv
from dataclasses import dataclass, replace
from datetime import datetime
import json
import math
from pathlib import Path
import threading
import time

from uuid import uuid4
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

import cv2
import numpy as np

import handle_capture_io as store
from red_view import load_handeye_matrix, pose6_to_transform


WINDOW = "Handle motion recorder"
IMAGE_SIZE = (640, 480)
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "handle_motion_captures"
HANDEYE_DIR = Path(__file__).resolve().parent / "handeye_data"
DEFAULT_IP = "192.168.3.15"
RTDE_HZ = 50.0
STALE_S = 0.5
MAX_DELTA_MS = 30.0
DEPTH_PREVIEW_MM = (160, 500)


@dataclass(frozen=True)
class Frame:
    color_bgr: np.ndarray
    depth_z16: np.ndarray
    host_monotonic_ns: int
    color_frame_number: int
    depth_frame_number: int
    color_timestamp_ms: float
    depth_timestamp_ms: float
    color_timestamp_domain: str
    depth_timestamp_domain: str


def calibration_settings(path: Path) -> dict:
    result = path.parent / "result.json"
    if not result.is_file():
        return {}
    data = json.loads(result.read_text(encoding="utf-8-sig"))
    if "result_convention" in data and not data["result_convention"].startswith("T_tcp_cam:"):
        raise ValueError(f"Unexpected hand-eye convention in {result}")
    return data.get("settings", {})


def resolve_mounting(args, serial: str) -> tuple[dict, str | None]:
    mounting = {"camera_pose_expected_static": True, "point_frame": "color_optical"}
    ip = args.robot_ip
    if not args.no_handeye:
        if args.handeye:
            candidates = [args.handeye.resolve()]
        else:
            # eyehand_YYYYMMDD_HHMMSS sorts chronologically. Exclude eye-to-hand data.
            candidates = sorted(HANDEYE_DIR.glob("eyehand_*/T_tcp_cam.txt"), reverse=True)
            root = HANDEYE_DIR / "T_tcp_cam.txt"
            if root.is_file():
                candidates.append(root)
        matches, untagged = [], []
        for path in candidates:
            settings = calibration_settings(path)
            config = settings.get("config", {})
            tag = settings.get("camera", {}).get("serial") or config.get("serial")
            if str(tag) == serial:
                matches.append((path, config))
            elif not tag:
                untagged.append((path, config))
            else:
                print(f"[skip] {path}: calibration serial {tag}, connected {serial}")
        if matches:
            path, config = matches[0]
        elif len(untagged) == 1 and (args.handeye or len(candidates) == 1):
            path, config = untagged[0]
            print("[warning] Calibration has no camera serial. Verify camera and active TCP.")
        elif not candidates and (args.camera_only or args.tcp_pose is not None):
            path = None
            print("[warning] No hand-eye matrix found. Saving camera coordinates only.")
        else:
            raise ValueError(f"No unambiguous hand-eye matrix for serial {serial}. "
                             "Use --handeye PATH or --no-handeye.")
        if path is not None:
            matrix = load_handeye_matrix(path)
            ip = ip or config.get("robot_ip")
            mounting.update(T_tcp_cam=matrix.tolist(), handeye_path=str(path),
                            serial_verified=bool(matches))
            print(f"[handeye] {path}  (verify the active TCP and camera mount)")
    if args.tcp_pose is not None:
        base_tcp = pose6_to_transform(args.tcp_pose)
        mounting["static_tcp_pose_xyz_m_rotvec_rad"] = args.tcp_pose
        if "T_tcp_cam" in mounting:
            mounting["T_base_cam"] = (base_tcp @ mounting["T_tcp_cam"]).tolist()
    receive = not args.camera_only and args.tcp_pose is None
    return mounting, (ip or DEFAULT_IP) if receive else None


@dataclass(frozen=True)
class RobotSample:
    host_ns: int
    ur_s: float
    q: tuple
    pose: tuple
    speed: tuple


ROBOT_COLUMNS = (
    "robot_host_monotonic_ns", "ur_timestamp_s",
    *(f"q{i}_rad" for i in range(1, 7)),
    "tcp_x_m", "tcp_y_m", "tcp_z_m", "tcp_rx_rad", "tcp_ry_rad", "tcp_rz_rad",
    "vx_m_s", "vy_m_s", "vz_m_s", "wx_rad_s", "wy_rad_s", "wz_rad_s",
)


class StationaryGate:
    """GUI-only interlock. Observe every distinct RTDE sample, even between video frames."""

    GAP_NS = 150_000_000
    WINDOW_NS = 600_000_000
    MIN_SAMPLES = 25

    def __init__(self, live=True):
        self.live = live
        self.lock = threading.Lock()
        self.block = self.failure = ""
        self.recording = False
        self._reset()

    def _reset(self, reason="等待连续静止反馈"):
        self.first = self.last = self.count = 0
        self.wait_reason = reason
        if self.recording and not self.failure:
            self.failure = reason

    def inhibit(self, reason):
        with self.lock:
            if reason != self.block:
                self.block = reason
                self._reset(reason or "等待停止后的连续静止反馈")

    def observe(self, ns, pose, speed, qd):
        with self.lock:
            if self.block:
                return
            if self.last and not 0 < ns - self.last <= self.GAP_NS:
                self._reset("UR 反馈不连续")
            if (max(map(abs, qd)) > 0.005 or math.hypot(*speed[:3]) > 0.001
                    or math.hypot(*speed[3:]) > 0.01):
                self._reset("关节或 TCP 仍在移动")
                return
            T = pose6_to_transform(pose)
            if self.count:
                delta = self.anchor[:3, :3].T @ T[:3, :3]
                if (np.linalg.norm(T[:3, 3] - self.anchor[:3, 3]) > 0.0005
                        or np.trace(delta) < 1 + 2 * math.cos(math.radians(0.2))):
                    self._reset("TCP 位姿发生漂移")
            if not self.count:
                self.first, self.anchor = ns, T
            self.last = ns
            self.count += 1
            stable = ns - self.first >= self.WINDOW_NS and self.count >= self.MIN_SAMPLES
            self.wait_reason = "" if stable else "等待机械臂停稳"

    def _reason(self):
        if self.live and self.count and time.monotonic_ns() - self.last > self.GAP_NS:
            self._reset("UR 反馈已过期")
        return self.failure or self.block or (self.wait_reason if self.live else "")

    def reason(self):
        with self.lock:
            return self._reason()

    def begin(self):
        with self.lock:
            reason = self._reason()
            if not reason:
                self.recording = True
            return reason

    def end(self):
        with self.lock:
            reason = self._reason()
            self.recording = False
            self.failure = ""
            self._reset()
            return reason


class RobotReader:
    """Poll the latest receive-only RTDE snapshot independently of image encoding."""

    def __init__(self, ip: str, gate=None):
        self.ip = ip
        self.gate = gate
        self.lock = threading.Lock()
        self.pending = deque(maxlen=500)  # bounded preview history, drained during capture
        self.stop = threading.Event()
        self.ready = threading.Event()
        self.last_ns = 0
        self.error = ""

    def __enter__(self):
        try:
            from rtde_receive import RTDEReceiveInterface
        except ImportError as exc:
            raise RuntimeError("Install ur-rtde in this Python environment or use --camera-only.") from exc
        print(f"[UR] Connecting to {self.ip} (receive only, {RTDE_HZ:g} Hz)")
        self.rx = RTDEReceiveInterface(self.ip, RTDE_HZ)
        self.thread = threading.Thread(target=self._poll, daemon=True)
        self.thread.start()
        try:
            self.ready.wait(3)
            self.check()
        except BaseException:
            self.close()
            raise
        return self

    def close(self):
        self.stop.set()
        self.thread.join()
        self.rx.disconnect()

    def __exit__(self, *exc):
        self.close()

    def _poll(self):
        previous = None
        try:
            while not self.stop.is_set():
                if not self.rx.isConnected():
                    raise RuntimeError("UR disconnected")
                stamp = self.rx.getTimestamp()
                host_ns = time.monotonic_ns()
                if not math.isfinite(stamp) or (previous is not None and stamp < previous):
                    raise RuntimeError("Invalid or decreasing controller timestamp")
                if stamp != previous and stamp > 0:
                    q = tuple(self.rx.getActualQ())
                    pose = tuple(self.rx.getActualTCPPose())
                    speed = tuple(self.rx.getActualTCPSpeed())
                    qd = tuple(self.rx.getActualQd()) if self.gate else ()
                    # Discard mixed snapshots if the RTDE packet changed between getters.
                    if self.rx.getTimestamp() != stamp:
                        continue
                    if any(len(v) != 6 for v in (q, pose, speed)) or not all(map(math.isfinite, q + pose + speed)):
                        raise RuntimeError("Invalid joint, TCP pose or speed vector")
                    if self.gate:
                        if len(qd) != 6 or not all(map(math.isfinite, qd)):
                            raise RuntimeError("无效的 UR 关节速度反馈")
                        self.gate.observe(host_ns, pose, speed, qd)
                    with self.lock:
                        self.pending.append(RobotSample(host_ns, stamp, q, pose, speed))
                        self.last_ns = host_ns
                    previous = stamp
                    self.ready.set()
                time.sleep(0.002)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
            if self.gate:
                self.gate.inhibit("UR 反馈异常")
            self.ready.set()

    def check(self):
        if self.error:
            raise RuntimeError(f"RTDE: {self.error}")
        if not self.last_ns or time.monotonic_ns() - self.last_ns > STALE_S * 1e9:
            raise RuntimeError("No fresh UR robot timestamp. Check RTDE, robot IP and connection.")

    def drain(self) -> list[RobotSample]:
        with self.lock:
            batch = list(self.pending)
            self.pending.clear()
        return batch


def write_array(archive, key, value):
    # One standard NPY member per frame. No full-sequence stack or final recompression.
    with archive.open(key + ".npy", "w") as member:
        np.lib.format.write_array(member, np.asarray(value), allow_pickle=False)


def write_color(archive, index, bgr):
    write_array(archive, store.frame_key(index, False), store.encode_color(bgr))


def write_robot(directory, take_id, samples):
    def vectors(name):
        return np.asarray([getattr(s, name) for s in samples], dtype=np.float64).reshape(-1, 6)

    with (directory / store.ROBOT).open("xb") as out:
        np.savez_compressed(out, take_id=take_id, sample_index=np.arange(len(samples), dtype=np.int64),
                            robot_host_monotonic_ns=np.array([s.host_ns for s in samples], dtype=np.int64),
                            ur_timestamp_s=np.array([s.ur_s for s in samples], dtype=np.float64),
                            actual_q=vectors("q"), actual_tcp_pose=vectors("pose"),
                            actual_tcp_speed=vectors("speed"))


class RobotLog:
    """Persist raw samples as frames arrive. Match after capture so both neighbours are available."""

    def __init__(self, reader: RobotReader, file):
        self.reader = reader
        self.file = file
        self.writer = csv.writer(file)
        self.writer.writerow(("sample_index", *ROBOT_COLUMNS))
        self.samples: list[RobotSample] = []
        self.frame_times: list[int] = []

    def collect(self):
        batch = self.reader.drain()
        if not self.frame_times:
            return
        if not self.samples:
            # Retain one predecessor for the first RGB-D frame, omit earlier preview.
            first = bisect_left([s.host_ns for s in batch], self.frame_times[0])
            batch = batch[max(0, first - 1):]
        for s in batch:
            self.writer.writerow((len(self.samples), s.host_ns, s.ur_s, *s.q, *s.pose, *s.speed))
            self.samples.append(s)
        self.file.flush()

    def finish(self, metadata: dict):
        # Give the last frame one RTDE period to obtain a successor on a normal stop.
        if self.frame_times and self.reader.last_ns < self.frame_times[-1]:
            time.sleep(1.5 / RTDE_HZ)
        self.collect()
        times = [s.host_ns for s in self.samples]
        matched = 0
        worst_ms = 0.0
        ref = None
        mounting = metadata["mounting"]
        matches = []
        for i, t in enumerate(self.frame_times):
            j = bisect_left(times, t)
            if j and (j == len(times) or t - times[j-1] <= times[j] - t):
                j -= 1
            delta = (times[j] - t) / 1e6 if times else None
            if delta is not None:
                worst_ms = max(worst_ms, abs(delta))
            if delta is None or abs(delta) > MAX_DELTA_MS:
                matches.append((0, delta, None, None, None))
                continue
            sample = self.samples[j]
            matches.append((1, delta, j, sample.host_ns, sample.ur_s))
            matched += 1
            if ref is None:
                ref = pose6_to_transform(sample.pose)
                mounting.update(reference_frame_index=i, reference_sample_index=j,
                                reference_T_base_tcp=ref.tolist())
                if "T_tcp_cam" in mounting:
                    mounting["T_base_cam"] = (ref @ mounting["T_tcp_cam"]).tolist()
        info = metadata["robot"]
        info.update(sample_count=len(times), matched_frames=matched,
                    unmatched_frames=len(self.frame_times) - matched,
                    max_abs_delta_ms=worst_ms if times and self.frame_times else None,
                    max_ur_gap_ms=max(((b.ur_s-a.ur_s)*1000 for a, b in zip(self.samples, self.samples[1:])),
                                      default=None))
        print(f"[sync] {matched}/{len(self.frame_times)} frames matched, {len(times)} UR samples")
        if matched < len(self.frame_times):
            print("[warning] Unmatched frames have sync_ok=0. Check Timestamps.csv.")
        if ref is not None:
            mm = deg = 0.0
            for sample in self.samples:
                pose = pose6_to_transform(sample.pose)
                mm = max(mm, float(np.linalg.norm(pose[:3, 3] - ref[:3, 3])) * 1000)
                relative = ref[:3, :3].T @ pose[:3, :3]
                cos_angle = np.clip((np.trace(relative) - 1) / 2, -1, 1)
                deg = max(deg, math.degrees(math.acos(cos_angle)))
            info.update(max_tcp_translation_from_ref_mm=float(mm), max_tcp_rotation_from_ref_deg=deg)
            print(f"[UR] Max TCP change from reference: {mm:.3f} mm, {deg:.3f} deg")
        return matches


def depth_preview_levels(scale_m_per_unit: float) -> np.ndarray:
    """Fixed Z16-to-Turbo index mapping so colors are comparable across frames."""
    near, far = DEPTH_PREVIEW_MM
    mm = np.arange(65536, dtype=np.float32) * (scale_m_per_unit * 1000)
    return np.clip((far - mm) * (255.0 / (far - near)), 0, 255).astype(np.uint8)


def open_preview(resources: ExitStack, path: Path, camera: dict) -> cv2.VideoWriter:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"),
        camera["color_fps"], (camera["width"], camera["height"]),
    )
    resources.callback(writer.release)
    if not writer.isOpened():
        raise OSError(f"Cannot open MP4 writer for {path}. Check the output path and OpenCV codec support.")
    return writer


class Recording:
    def __init__(self, output: Path, direction: str, camera: dict, mounting: dict,
                 robot: RobotReader | None = None, *, fixture_id: str = ""):
        started = datetime.now().astimezone()
        self.directory = output / f"{started:%Y%m%d_%H%M%S_%f}_{direction}"
        self.directory.mkdir(parents=True)
        self.frame_count = 0
        self.metadata = {
            "format_version": 3,
            "take_id": uuid4().hex,
            "fixture_id": fixture_id,
            "started_at": started.isoformat(),
            "status": "recording",
            "direction": direction,
            "camera": camera,
            "mounting": dict(mounting),
            "robot": {"enabled": False},
            "frames_index": store.TIMES,
            "events_index": "Timestamps.csv / events (JSON list)",
            "color_encoding": store.COLOR_ENCODING,
            "color_raw": store.RGB, "color_key": "color_bgr_{index:06d}",
            "depth_raw": store.DEPTH, "depth_key": "depth_z16_{index:06d}",
            "preview_video": "RGB.mp4",
            "depth_preview_video": "Depth.mp4",
            "depth_preview": {
                "range_mm": list(DEPTH_PREVIEW_MM),
                "colormap": "Turbo, near red to far purple, clipped at range limits",
                "invalid": "Z16 zero is black",
                "note": "Display only. Use the aligned Z16 arrays in Depth_raw.npz for measurements.",
            },
            "preview_fps": camera["color_fps"],
            "timing_note": "Both previews use fixed FPS and the same frame_index. Use Timestamps.csv for sample timing.",
        }

        with ExitStack() as resources:
            self.robot_log = None
            self.robot_journal = self.directory / ".robot.csv.tmp"
            if robot is not None:
                self.metadata["robot"] = {
                    "enabled": True, "ip": robot.ip, "requested_hz": RTDE_HZ,
                    "raw": store.ROBOT, "matched": store.TIMES,
                    "max_match_ms": MAX_DELTA_MS,
                    "sync_method": "Nearest PC monotonic observation time. delta_ms = robot minus frame. No hardware sync.",
                    "pose": "UR actual active TCP in base, metres and rotation vector radians",
                    "ur_timestamp_s": "Seconds since controller startup",
                    "T_base_cam_note": "First matched frame only. Recompute per pose if TCP moved.",
                }
                file = resources.enter_context(
                    self.robot_journal.open("x", encoding="utf-8", newline="")
                )
                self.robot_log = RobotLog(robot, file)
            self.depth_levels = depth_preview_levels(camera["depth_scale_m_per_unit"])
            self.video = open_preview(resources, self.directory / self.metadata["preview_video"], camera)
            self.depth_video = open_preview(resources, self.directory / self.metadata["depth_preview_video"], camera)
            self.archives = []
            # PNG payloads are already compressed. Keep independent random access per frame.
            for name, codec, level in ((store.RGB, ZIP_STORED, None), (store.DEPTH, ZIP_DEFLATED, 5)):
                archive = resources.enter_context(ZipFile(
                    self.directory / name, "x", compression=codec, compresslevel=level))
                write_array(archive, "take_id", self.metadata["take_id"])
                self.archives.append(archive)
            # Each stream is serial, with the three independent encoders running in parallel.
            # ExitStack drains them before closing the archives and both preview writers.
            self.encoders = [resources.enter_context(ThreadPoolExecutor(max_workers=1))
                             for _ in range(3)]
            self.pending = deque()
            self.frame_file = resources.enter_context(
                (self.directory / store.TIMES).open("x", encoding="utf-8", newline="")
            )
            self.frames = csv.writer(self.frame_file)
            self.events = {}
            self.frames.writerow((
                "frame_index", "take_id", "host_monotonic_ns",
                "color_frame_number", "depth_frame_number", "color_timestamp_ms",
                "depth_timestamp_ms", "color_timestamp_domain", "depth_timestamp_domain",
            ))
            self.frame_file.flush()
            self._save_metadata()
            self.resources = resources.pop_all()

    def _save_metadata(self) -> None:
        path = self.directory / store.PARAMS
        pending = path.with_suffix(".json.tmp")
        pending.write_text(json.dumps(self.metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        pending.replace(path)

    def _write_previews(self, frame: Frame) -> None:
        depth_bgr = cv2.applyColorMap(self.depth_levels[frame.depth_z16], cv2.COLORMAP_TURBO)
        depth_bgr[frame.depth_z16 == 0] = 0
        self.video.write(frame.color_bgr)
        self.depth_video.write(depth_bgr)

    def append(self, frame: Frame) -> int:
        index = self.frame_count
        height = self.metadata["camera"]["height"]
        width = self.metadata["camera"]["width"]
        if frame.color_bgr.shape != (height, width, 3) or frame.color_bgr.dtype != np.uint8:
            raise ValueError("Expected a BGR8 color image matching the configured profile.")
        if frame.depth_z16.shape != (height, width) or frame.depth_z16.dtype != np.uint16:
            raise ValueError("Expected an aligned 16-bit depth image matching the color profile.")

        # get_frame owns its buffers. Snapshot public append inputs too, so callers can reuse them.
        while self.pending and (len(self.pending) >= 6 or all(f.done() for f in self.pending[0])):
            self._drain_one()
        snapshot = replace(frame, color_bgr=frame.color_bgr.copy(), depth_z16=frame.depth_z16.copy())
        self.pending.append((
            self.encoders[0].submit(write_color, self.archives[0], index, snapshot.color_bgr),
            self.encoders[1].submit(write_array, self.archives[1], store.frame_key(index, True), snapshot.depth_z16),
            self.encoders[2].submit(self._write_previews, snapshot),
        ))
        self.frames.writerow((
            index, self.metadata["take_id"], frame.host_monotonic_ns,
            frame.color_frame_number, frame.depth_frame_number,
            frame.color_timestamp_ms, frame.depth_timestamp_ms,
            frame.color_timestamp_domain, frame.depth_timestamp_domain,
        ))
        self.frame_file.flush()
        self.frame_count += 1
        if self.robot_log:
            self.robot_log.frame_times.append(frame.host_monotonic_ns)
            self.robot_log.collect()
        return index

    def mark(self, index: int, label: str) -> None:
        if not 0 <= index < self.frame_count:
            raise ValueError("标记帧不存在。")
        self.events.setdefault(index, []).append(label)

    def _drain_one(self):
        for job in self.pending.popleft():
            job.result()

    def _finish_index(self, matches):
        path = self.directory / store.TIMES
        tmp = path.with_suffix(".csv.tmp")
        with path.open(encoding="utf-8", newline="") as src, tmp.open("x", encoding="utf-8", newline="") as out:
            rows, writer = csv.reader(src), csv.writer(out)
            writer.writerow((*next(rows), "sync_ok", "delta_ms", "sample_index",
                             "robot_host_monotonic_ns", "ur_timestamp_s", "events"))
            for i, (row, match) in enumerate(zip(rows, matches, strict=True)):
                writer.writerow((*row, *match, json.dumps(self.events.get(i, []), ensure_ascii=False)))
        tmp.replace(path)

    def _check_videos(self):
        for key in ("preview_video", "depth_preview_video"):
            path = self.directory / self.metadata[key]
            video = cv2.VideoCapture(str(path))
            try:
                if not video.isOpened() or int(video.get(cv2.CAP_PROP_FRAME_COUNT)) != self.frame_count:
                    raise OSError(f"{path.name} 视频帧数与原始数据不一致。")
            finally:
                video.release()

    def finish(self, status: str, error: str = "") -> None:
        ended = datetime.now().astimezone().isoformat()
        try:
            try:
                if self.robot_log:
                    matches = self.robot_log.finish(self.metadata)
                else:
                    matches = [(0, None, None, None, None)] * self.frame_count
                while self.pending:
                    self._drain_one()
            finally:
                self.resources.close()
            self.metadata["frame_count"] = self.frame_count
            write_robot(self.directory, self.metadata["take_id"],
                        self.robot_log.samples if self.robot_log else [])
            self._finish_index(matches)
            store.check_archives(self.directory, self.metadata)
            if status == "complete":
                if not self.frame_count:
                    raise ValueError("未收到完整 RGB-D 帧。")
                self._check_videos()
            if self.robot_log:
                self.robot_journal.unlink()
        except BaseException as exc:
            status, error = "error", str(exc) or type(exc).__name__
            raise
        finally:
            self.metadata.update(
                status=status, frame_count=self.frame_count, ended_at=ended
            )
            if error:
                self.metadata["error"] = error
            self._save_metadata()
        print(f"[{status}] {self.frame_count} RGB-D frames saved to {self.directory}")


def camera_metadata(rs, profile) -> dict:
    color = profile.get_stream(rs.stream.color).as_video_stream_profile()
    depth = profile.get_stream(rs.stream.depth).as_video_stream_profile()
    intr = color.get_intrinsics()
    device = profile.get_device()
    return {
        "name": device.get_info(rs.camera_info.name),
        "serial": device.get_info(rs.camera_info.serial_number),
        "width": intr.width,
        "height": intr.height,
        "color_fps": color.fps(),
        "depth_fps": depth.fps(),
        "color_intrinsics": {
            "fx": intr.fx, "fy": intr.fy, "ppx": intr.ppx, "ppy": intr.ppy,
            "distortion_model": str(intr.model), "coefficients": list(intr.coeffs),
        },
        "depth_alignment": "color",
        "point_coordinate_frame": "color_optical",
        "depth_format": "Z16",
        "depth_scale_m_per_unit": device.first_depth_sensor().get_depth_scale(),
    }


def get_frame(pipeline, align) -> Frame | None:
    ready, frames = pipeline.try_wait_for_frames(200)
    if not ready:
        return None
    received_ns = time.monotonic_ns()
    color = frames.get_color_frame()
    depth = frames.get_depth_frame()
    if not color or not depth:
        return None
    aligned_depth = align.process(frames).get_depth_frame()
    if not aligned_depth:
        return None
    return Frame(
        color_bgr=np.asanyarray(color.get_data()).copy(),
        depth_z16=np.asanyarray(aligned_depth.get_data()).copy(),
        host_monotonic_ns=received_ns,
        color_frame_number=color.get_frame_number(),
        depth_frame_number=depth.get_frame_number(),
        color_timestamp_ms=color.get_timestamp(),
        depth_timestamp_ms=depth.get_timestamp(),
        color_timestamp_domain=str(color.get_frame_timestamp_domain()),
        depth_timestamp_domain=str(depth.get_frame_timestamp_domain()),
    )


def show_frame(frame: Frame, direction: str, recording: Recording | None, mark: str, mode: str) -> None:
    display = cv2.copyMakeBorder(frame.color_bgr, 0, 55, 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 24))
    status = f"REC  {recording.frame_count} frames" if recording else "PREVIEW"
    direction_text = direction.replace("_to_", " -> ")
    height = frame.color_bgr.shape[0]
    cv2.putText(display, f"{status}   {direction_text}   {mode}   {mark}", (10, height + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (100, 220, 255) if recording else (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(display, "R start/stop | 1/2 direction | A/B endpoint | M intermediate | Q quit",
                (10, height + 43), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.imshow(WINDOW, display)


def window_is_visible() -> bool:
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        # Some HighGUI backends destroy the native window before this query.
        return False


def run_camera(rs, args: argparse.Namespace) -> None:
    if not len(rs.context().query_devices()):
        raise RuntimeError("No RealSense camera detected. Connect the D435i and try again.")
    pipeline = rs.pipeline()
    config = rs.config()
    if args.serial:
        config.enable_device(args.serial)
    config.enable_stream(rs.stream.color, *IMAGE_SIZE, rs.format.bgr8, args.fps)
    config.enable_stream(rs.stream.depth, *IMAGE_SIZE, rs.format.z16, args.fps)
    profile = pipeline.start(config)

    recording = None
    status = "complete"
    error = ""
    resources = ExitStack()
    resources.callback(cv2.destroyAllWindows)
    resources.callback(pipeline.stop)
    direction = args.direction
    last_mark = ""
    try:
        camera = camera_metadata(rs, profile)
        print(f"[camera] {camera['name']}   serial {camera['serial']}")
        mounting, ip = resolve_mounting(args, camera["serial"])
        robot = resources.enter_context(RobotReader(ip)) if ip else None
        mode = "UR live" if robot else ("TCP static" if args.tcp_pose is not None else "Camera only")
        mode += " | HE loaded" if "T_tcp_cam" in mounting else " | No HE"
        print(f"[mode] {mode}")
        align = rs.align(rs.stream.color)
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 960, 800)
        print("R start/stop | 1/2 direction | A/B endpoint | M intermediate | Q/Esc quit")
        last_frame_at = time.monotonic()
        while True:
            frame = get_frame(pipeline, align)
            if robot:
                robot.check()
            index = None
            if frame is not None:
                last_frame_at = time.monotonic()
                if recording is not None:
                    index = recording.append(frame)
                show_frame(frame, direction, recording, last_mark, mode)
            elif time.monotonic() - last_frame_at > 3.0:
                raise RuntimeError("No complete RGB-D frames received for 3 seconds.")

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")) or not window_is_visible():
                break
            if key in (ord("r"), ord("R")) and recording is not None:
                finished, recording = recording, None
                finished.finish("complete")
                last_frame_at = time.monotonic()
                last_mark = ""
            elif key in (ord("r"), ord("R")) and frame is not None:
                recording = Recording(args.output, direction, camera, mounting, robot)
                recording.append(frame)
                print(f"[recording] {recording.directory}")
            elif recording is None and key in (ord("1"), ord("2")):
                direction = "A_to_B" if key == ord("1") else "B_to_A"
            elif recording is not None and index is not None and key in b"aAbBmM":
                label = {"A": "A", "B": "B", "M": "intermediate"}[chr(key).upper()]
                recording.mark(index, label)
                last_mark = f"Marked {label} at {index}"
                print(f"[mark] {last_mark}")
    except KeyboardInterrupt:
        status = "interrupted"
    except Exception as exc:
        status = "error"
        error = str(exc)
        raise
    finally:
        try:
            if recording is not None:
                recording.finish(status, error)
        finally:
            resources.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Folder for recording sessions")
    parser.add_argument("--fps", type=int, choices=(15, 30), default=30, help="D435i stream FPS (default 30)")
    parser.add_argument("--direction", choices=("A_to_B", "B_to_A"), default="A_to_B")
    parser.add_argument("--serial", help="RealSense device serial when selecting a specific camera")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--robot-ip", help=f"Read-only RTDE (default: calibration IP or {DEFAULT_IP})")
    mode.add_argument("--camera-only", action="store_true", help="Record without any UR connection")
    mode.add_argument("--tcp-pose", type=float, nargs=6, metavar=("X", "Y", "Z", "RX", "RY", "RZ"),
                      help="Static TCP in base (m, rotation vector rad), disables RTDE")
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument("--handeye", type=Path, help="Explicit T_tcp_cam text matrix in metres")
    calibration.add_argument("--no-handeye", action="store_true", help="Skip hand-eye and base transforms")
    args = parser.parse_args()

    try:
        import pyrealsense2 as rs
    except ImportError:
        parser.exit(1, "[error] pyrealsense2 is required for camera recording.\n")

    try:
        run_camera(rs, args)
    except (OSError, RuntimeError, ValueError, cv2.error) as exc:
        print(f"[error] {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
