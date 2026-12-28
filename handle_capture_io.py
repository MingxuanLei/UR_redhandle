"""Lossless frame codec and RGB-D readers for recording, fitting and endpoint checks."""
from contextlib import ExitStack, contextmanager
import csv
import json
from pathlib import Path
from zipfile import BadZipFile
import zlib

import cv2
import numpy as np
from red_view import pose6_to_transform

PARAMS = "Camera_params.json"
TIMES = "Timestamps.csv"
ROBOT = "Robot_data.npz"
RGB = "RGB_raw.npz"
COLOR_ENCODING = "bgr8_green_pair_delta_png_v1"
DEPTH = "Depth_raw.npz"
FILES = (PARAMS, TIMES, ROBOT, RGB, DEPTH, "RGB.mp4", "Depth.mp4")
POSE_FIELDS = ("tcp_x_m", "tcp_y_m", "tcp_z_m", "tcp_rx_rad", "tcp_ry_rad", "tcp_rz_rad")


def frame_key(index, depth):
    return ("depth_z16_" if depth else "color_bgr_") + f"{index:06d}"


def encode_color(bgr):
    """Encode one frame without subsampling. All differences wrap modulo 256."""
    if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8:
        raise ValueError("Expected BGR8.")
    b, g, r = cv2.split(bgr)
    # Consecutive pixels often share chroma. Keep every residual, including at
    # clipped highlights. Flatten both planes together so odd widths also work.
    pairs = np.vstack((b - g, r - g)).reshape(-1, 2)
    first = pairs[:, 0].reshape(g.shape)
    residual = (pairs[:, 1] - pairs[:, 0]).reshape(g.shape)
    ok, png = cv2.imencode(".png", np.vstack((g, first, residual)), [
        cv2.IMWRITE_PNG_COMPRESSION, 1, cv2.IMWRITE_PNG_STRATEGY, cv2.IMWRITE_PNG_STRATEGY_RLE])
    if not ok:
        raise ValueError("彩色帧无损编码失败。")
    return png.ravel()


def decode_color(payload, height, width):
    """Decode the three stacked grayscale planes to the original BGR8 pixels."""
    if (payload.ndim != 1 or payload.dtype != np.uint8 or
            payload[:8].tobytes() != b"\x89PNG\r\n\x1a\n" or
            int.from_bytes(payload[16:20].tobytes(), "big") != width or
            int.from_bytes(payload[20:24].tobytes(), "big") != 3 * height):
        raise ValueError("彩色帧头部或尺寸异常。")
    packed = cv2.imdecode(payload, cv2.IMREAD_UNCHANGED)
    if packed is None or packed.shape != (3 * height, width) or packed.dtype != np.uint8:
        raise ValueError("彩色帧无损解码失败。")
    g, first, residual = np.split(packed, 3)
    diffs = np.empty((2 * height, width), dtype=np.uint8)
    pairs = diffs.reshape(-1, 2)
    pairs[:, 0] = first.ravel()
    pairs[:, 1] = (first + residual).ravel()
    return cv2.merge((g + diffs[:height], g, g + diffs[height:]))


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def metadata(folder):
    path = folder / PARAMS
    if not path.is_file():
        path = folder / "session.json"
    if not path.is_file():
        raise ValueError(f"请选择包含 {PARAMS} 或旧版 session.json 的单次采集目录。")
    meta = json.loads(path.read_text(encoding="utf-8-sig"))
    if path.name == PARAMS and meta.get("format_version") != 3:
        raise ValueError("无法识别采集格式版本。")
    return meta


@contextmanager
def archive(path, meta):
    try:
        with np.load(path, allow_pickle=False) as src:
            if str(src["take_id"].item()) != meta["take_id"]:
                raise ValueError(f"{path.name} 与相机参数不属于同一次录制。")
            yield src
    except (BadZipFile, EOFError, zlib.error, KeyError, AttributeError) as exc:
        raise ValueError(f"无法读取 {path.name}，请检查文件完整性。{exc}") from exc


def check_archives(folder, meta):
    for depth, name in enumerate((RGB, DEPTH)):
        with archive(folder / name, meta) as src:
            n = meta["frame_count"]
            if (len(src.files) != n + 1 or
                    set(src.files) != {"take_id", *(frame_key(i, depth) for i in range(n))}):
                raise ValueError(f"{name} 帧数或帧编号与采集记录不符。")


class FrameReader:
    """Hold the two archives open for a sequential pass. Never inflate a whole take."""

    def __init__(self, folder, meta, frames):
        self.folder, self.meta, self.frames = folder, meta, frames
        self.resources = ExitStack()
        self.handles = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.resources.close()
        self.handles.clear()

    def read(self, index, depth=False):
        cam = self.meta["camera"]
        if self.meta.get("format_version") == 3:
            name = DEPTH if depth else RGB
            if name not in self.handles:
                self.handles[name] = self.resources.enter_context(archive(self.folder / name, self.meta))
            try:
                a = self.handles[name][frame_key(index, depth)]
                if not depth and "color_encoding" in self.meta:
                    if self.meta["color_encoding"] != COLOR_ENCODING:
                        raise ValueError("不支持的彩色编码。")
                    a = decode_color(a, cam["height"], cam["width"])
            except (BadZipFile, EOFError, zlib.error, KeyError, ValueError, cv2.error) as exc:
                raise ValueError(f"{name} 第 {index} 帧读取失败，检查压缩包是否完整。") from exc
        else:
            name = self.frames[index]["depth_path" if depth else "color_path"]
            a = cv2.imdecode(np.fromfile(self.folder / name, np.uint8), cv2.IMREAD_UNCHANGED)
        shape = (cam["height"], cam["width"]) + (() if depth else (3,))
        if a is None or a.shape != shape or a.dtype != (np.uint16 if depth else np.uint8):
            raise ValueError(f"{name} 第 {index} 帧尺寸或数据类型异常。")
        return a


def robot_matches(folder, meta, frames):
    info = meta["robot"]
    n = info["sample_count"]
    with archive(folder / ROBOT, meta) as data:
        host, ur = data["robot_host_monotonic_ns"], data["ur_timestamp_s"]
        poses = data["actual_tcp_pose"]
        if (host.shape != (n,) or ur.shape != (n,) or host.dtype != np.int64
                or not np.isfinite(ur).all() or np.any(np.diff(host) < 0) or np.any(np.diff(ur) <= 0)
                or not np.array_equal(data["sample_index"], np.arange(n))
                or any(x.shape != (n, 6) or not np.isfinite(x).all()
                       for x in (poses, data["actual_q"], data["actual_tcp_speed"]))):
            raise ValueError("Robot_data.npz 样本数量、时间或状态数据异常。")
    matches = {}
    for i, row in enumerate(frames):
        if row["take_id"] != meta["take_id"] or row["sync_ok"] not in ("0", "1"):
            raise ValueError(f"第 {i} 帧的采集编号或同步标志异常。")
        if row["sync_ok"] == "0":
            continue
        j = int(row["sample_index"])
        if not 0 <= j < n:
            raise ValueError(f"第 {i} 帧对应的 UR 样本序号越界。")
        delta = (int(host[j]) - int(row["host_monotonic_ns"])) / 1e6
        if (int(row["robot_host_monotonic_ns"]) != host[j] or float(row["ur_timestamp_s"]) != ur[j]
                or float(row["delta_ms"]) != delta or abs(delta) > info["max_match_ms"]):
            raise ValueError(f"第 {i} 帧的机器人时间戳或匹配偏差不一致。")
        matches[i] = dict(row, frame_host_monotonic_ns=row["host_monotonic_ns"],
                          **dict(zip(POSE_FIELDS, poses[j])))
    if len(matches) != info["matched_frames"]:
        raise ValueError("UR 匹配帧数与采集记录不一致。")
    if matches:
        i = next(iter(matches))
        j = int(matches[i]["sample_index"])
        mounting = meta["mounting"]
        if (i != mounting["reference_frame_index"] or j != mounting["reference_sample_index"]
                or not np.allclose(pose6_to_transform(poses[j]), mounting["reference_T_base_tcp"])):
            raise ValueError("参考帧的 UR 位姿与相机参数不一致。")
    return matches


def read_capture(folder, direction):
    """Require a complete, calibrated take with live UR observations for base-frame fitting."""
    folder = Path(folder)
    meta = metadata(folder)
    if meta["status"] != "complete" or meta["direction"] != direction:
        raise ValueError(f"请选择录制完整的 {direction} 目录，当前状态 {meta['status']}。")
    mounting = meta["mounting"]
    if not meta.get("robot", {}).get("enabled") or not mounting.get("T_tcp_cam"):
        raise ValueError("该记录缺少 UR 同步数据或手眼矩阵。请使用实时 UR 和手眼标定录制。")
    if not meta["robot"].get("matched_frames") or "reference_T_base_tcp" not in mounting:
        raise ValueError("未找到匹配的 UR 数据。")
    new = meta.get("format_version") == 3
    frames = csv_rows(folder / (TIMES if new else "frames.csv"))
    if len(frames) != meta["frame_count"] or len(frames) < 60:
        raise ValueError("帧数不完整或少于 60 帧，请保留首尾静止段。")
    if any(int(row["frame_index"]) != i for i, row in enumerate(frames)):
        raise ValueError("采集帧编号不连续。")
    if new:
        for key in ("color_timestamp_ms", "depth_timestamp_ms"):
            ts = np.asarray([float(row[key]) for row in frames])
            if not np.isfinite(ts).all() or (key == "color_timestamp_ms" and np.any(np.diff(ts) <= 0)):
                raise ValueError(f"采集时间戳异常 {key}。")
        check_archives(folder, meta)
        sync = robot_matches(folder, meta, frames)
        hand = np.asarray(mounting["T_tcp_cam"], dtype=float)
        base = np.asarray(mounting["T_base_cam"], dtype=float)
    else:
        sync = {int(r["frame_index"]): r for r in csv_rows(folder / "frame_robot.csv")}
        hand = np.loadtxt(folder / "T_tcp_cam.txt")
        base = np.loadtxt(folder / "T_base_cam.txt")
    ref = np.asarray(mounting["reference_T_base_tcp"], dtype=float)
    if (any(m.shape != (4, 4) or not np.isfinite(m).all() for m in (ref, base, hand))
            or not np.allclose(hand, mounting["T_tcp_cam"])
            or not np.allclose(ref @ hand, base, atol=1e-7)):
        raise ValueError(f"{folder.name} 手眼标定或基坐标变换不一致。")
    return meta, frames, sync, hand, base
