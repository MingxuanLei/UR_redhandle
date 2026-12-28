#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""D435i red handle detection with separate unobstructed camera + info panel.

This is a READ-ONLY perception/pose-display program; it never moves UR5e or gripper.

Features:
- HSV dual red ranges, morphology, elongation and area filtering
- PCA center and 2D major-axis angle
- Color-aligned RealSense depth with masked robust median
- Optional ROI, temporal stability indication, quiet terminal output
- Press Q or ESC to quit, R to choose ROI, C to clear ROI, S to save a sample
- --image to test a still photograph without a RealSense camera
- estimate_grasp_center_3d: visible surface -> estimated cylinder axis center
  (requires measured red-handle diameter at selected grip location)
- camera_to_robot_base: T_base_tcp @ T_tcp_cam @ P_camera, read-only RTDE
- default hand-eye path: ./handeye_data/T_tcp_cam.txt, relative to this script

Important: this is an APPROXIMATE grasp-center estimate, not a verified 6D
pose; do not use its output as a robot motion target without validation.
Assumes current active UR TCP = calibrated gripper grasp TCP and T_tcp_cam
means ^TCP T_camera, using the COLOR optical camera coordinate frame.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import time
from typing import Optional, Callable

import cv2
import numpy as np


WINDOW = "Red Handle Detection"
MASK_WINDOW = "Red Mask"
PANEL_WIDTH = 336  # Coordinates/status are drawn here, never on camera pixels.


@dataclass
class Detection:
    center: tuple[float, float]
    angle_deg: float   # major axis: [0, 180), with no arrow/sign
    area_px: float
    aspect: float
    contour: np.ndarray
    target_mask: np.ndarray
    surface_xyz_m: Optional[tuple[float, float, float]] = None
    valid_depth_pixels: int = 0
    stable: bool = False
    grasp_xyz_camera_m: Optional[tuple[float, float, float]] = None
    grasp_xyz_base_m: Optional[tuple[float, float, float]] = None
    handle_axis_camera: Optional[tuple[float, float, float]] = None
    grasp_status: str = "Not estimated"
    base_status: str = "No live TCP pose"
    tcp_pose_used: Optional[tuple[float, ...]] = None


def parse_roi(value: Optional[str]) -> Optional[tuple[int, int, int, int]]:
    if not value:
        return None
    try:
        vals = tuple(int(v.strip()) for v in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("ROI format must be x,y,w,h") from exc
    if len(vals) != 4 or any(v < 0 for v in vals) or vals[2] == 0 or vals[3] == 0:
        raise argparse.ArgumentTypeError("ROI must be x,y,w,h with positive width/height")
    return vals


def clipped_roi(roi: Optional[tuple[int, int, int, int]],
                width: int, height: int) -> Optional[tuple[int, int, int, int]]:
    if roi is None:
        return None
    x, y, rw, rh = roi
    x1, y1 = min(x + rw, width), min(y + rh, height)
    x, y = min(x, width), min(y, height)
    if x >= x1 or y >= y1:
        return None
    return x, y, x1 - x, y1 - y


def detect_red_handle(
    bgr: np.ndarray,
    *,
    roi: Optional[tuple[int, int, int, int]] = None,
    min_area: float = 120.0,
    min_aspect: float = 1.35,
    saturation_min: int = 100,
    value_min: int = 65,
) -> tuple[Optional[Detection], np.ndarray]:
    """Pure OpenCV detection; usable for static-photo testing."""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    lower_red = cv2.inRange(
        hsv, (0, saturation_min, value_min), (10, 255, 255)
    )
    upper_red = cv2.inRange(
        hsv, (170, saturation_min, value_min), (179, 255, 255)
    )
    binary = cv2.bitwise_or(lower_red, upper_red)

    current_roi = clipped_roi(roi, w, h)
    if roi is not None:
        roi_mask = np.zeros((h, w), dtype=np.uint8)
        if current_roi is None:
            return None, roi_mask
        x, y, rw, rh = current_roi
        roi_mask[y:y + rh, x:x + rw] = 255
        binary = cv2.bitwise_and(binary, roi_mask)

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_open)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_close)
    # Morphology must not pull pixels back outside a manually selected ROI.
    if roi is not None and current_roi is not None:
        binary = cv2.bitwise_and(binary, roi_mask)

    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    ranked: list[tuple[float, np.ndarray, float]] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area:
            continue
        (_, _), (rect_w, rect_h), _ = cv2.minAreaRect(contour)
        short_side = min(rect_w, rect_h)
        if short_side < 1:
            continue
        aspect = max(rect_w, rect_h) / short_side
        if aspect < min_aspect:
            continue
        ranked.append((area, contour, aspect))

    if not ranked:
        return None, binary

    area, contour, aspect = max(ranked, key=lambda item: item[0])
    target_mask = np.zeros_like(binary)
    cv2.drawContours(target_mask, [contour], -1, 255, cv2.FILLED)
    # Keep target only; restrict to HSV-red pixels in its contour.
    target_mask = cv2.bitwise_and(binary, target_mask)

    ys, xs = np.nonzero(target_mask)
    if len(xs) < 10:
        return None, binary
    points = np.column_stack((xs, ys)).astype(np.float64)
    center = points.mean(axis=0)
    covariance = np.cov(points.T)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    major = eigenvectors[:, np.argmax(eigenvalues)]
    angle = float(np.degrees(np.arctan2(major[1], major[0])) % 180.0)
    result = Detection(
        center=(float(center[0]), float(center[1])),
        angle_deg=angle,
        area_px=area,
        aspect=float(aspect),
        contour=contour,
        target_mask=target_mask,
    )
    return result, binary


def robust_depth_m(
    depth_raw: np.ndarray,
    target_mask: np.ndarray,
    center: tuple[float, float],
    depth_scale: float,
    *,
    radius: int = 10,
    min_pixels: int = 8,
    range_m: tuple[float, float] = (0.12, 2.0),
) -> tuple[Optional[float], int]:
    """Median depth from valid pixels INSIDE the red region near the center."""
    h, w = depth_raw.shape
    u, v = (int(round(center[0])), int(round(center[1])))
    x0, x1 = max(0, u - radius), min(w, u + radius + 1)
    y0, y1 = max(0, v - radius), min(h, v + radius + 1)
    if x0 >= x1 or y0 >= y1:
        return None, 0
    raw = depth_raw[y0:y1, x0:x1]
    red = target_mask[y0:y1, x0:x1] > 0
    values = raw[red & (raw > 0)].astype(np.float64) * depth_scale
    values = values[(values >= range_m[0]) & (values <= range_m[1])]
    if len(values) < min_pixels:
        return None, len(values)

    # Remove obvious isolated depth outliers while keeping real surface geometry.
    median = float(np.median(values))
    values = values[np.abs(values - median) <= 0.03]
    if len(values) < min_pixels:
        return None, len(values)
    return float(np.median(values)), len(values)



# -----------------------------------------------------------------------------
# New feature 1: handle center estimation (not just the visible red surface)
# -----------------------------------------------------------------------------

def estimate_grasp_center_3d(
    detection: Detection,
    depth_raw: np.ndarray,
    depth_scale: float,
    intrinsics: object,
    handle_diameter_m: Optional[float],
    *,
    min_depth: float = 0.12,
    max_depth: float = 2.0,
    deproject_fn: Optional[Callable] = None,
) -> Detection:
    """Estimate cylinder-axis center at the PCA-selected red-handle section.

    A single-view depth camera observes the *surface*, not the center. If the
    diameter is unknown, this returns ONLY the surface point; it does not fake
    a 3D grasp center. With a measured diameter, use a locally estimated 3D
    longitudinal axis and a camera-facing radial offset of radius D/2.

    Assumptions: locally near-cylindrical handle of supplied diameter; viewing
    its side, not its tip; PCA center is the intended grasp section. Its ridges,
    depth noise and oblique viewing angles cause model errors. Validate against
    measured geometry before treating the result as a grasp target.
    """
    if deproject_fn is None:
        import pyrealsense2 as rs
        deproject_fn = rs.rs2_deproject_pixel_to_point

    detection.surface_xyz_m = None
    detection.grasp_xyz_camera_m = None
    detection.handle_axis_camera = None
    detection.grasp_status = "Depth unavailable"
    detection.valid_depth_pixels = 0

    z, count = robust_depth_m(
        depth_raw, detection.target_mask, detection.center, depth_scale,
        radius=9, min_pixels=7, range_m=(min_depth, max_depth)
    )
    detection.valid_depth_pixels = count
    if z is None:
        return detection
    p_surface = np.asarray(deproject_fn(
        intrinsics, list(map(float, detection.center)), float(z)), dtype=float
    )
    if p_surface.shape != (3,) or not np.isfinite(p_surface).all():
        detection.grasp_status = "Invalid 3D surface point"
        return detection
    detection.surface_xyz_m = tuple(float(v) for v in p_surface)

    if handle_diameter_m is None:
        detection.grasp_status = "Surface only: specify --handle-diameter-mm"
        return detection

    # Obtain evenly spaced cross-section samples along the handle's 2D PCA axis.
    # Depth is sampled only from HSV-red pixels to avoid the metal background.
    ys, xs = np.nonzero(detection.target_mask)
    a = np.deg2rad(detection.angle_deg)
    direction2 = np.array([np.cos(a), np.sin(a)], dtype=float)
    pixels = np.column_stack((xs, ys)).astype(float)
    coords = (pixels - np.asarray(detection.center)) @ direction2
    length = float(np.percentile(coords, 95) - np.percentile(coords, 5))
    if length < 35:
        detection.grasp_status = "Handle too small for a reliable 3D axis"
        return detection

    samples = []
    # Endpoints are sufficiently separated while avoiding tip/root irregularities.
    for fraction in (-0.30, -0.15, 0.0, 0.15, 0.30):
        uv = np.asarray(detection.center) + fraction * length * direction2
        zi, n = robust_depth_m(
            depth_raw, detection.target_mask, (float(uv[0]), float(uv[1])),
            depth_scale, radius=6, min_pixels=5,
            range_m=(min_depth, max_depth)
        )
        if zi is None:
            continue
        point = np.asarray(deproject_fn(
            intrinsics, [float(uv[0]), float(uv[1])], float(zi)
        ), dtype=float)
        if point.shape == (3,) and np.isfinite(point).all():
            samples.append(point)

    if len(samples) < 3:
        detection.grasp_status = "Insufficient depth samples for 3D axis"
        return detection
    array = np.asarray(samples)
    _, singular, vh = np.linalg.svd(array - array.mean(axis=0), full_matrices=False)
    axis = vh[0]
    # If axis points are too short/noisy, estimation is untrustworthy.
    longitudinal_spread = float(singular[0])
    if longitudinal_spread < 0.018:
        detection.grasp_status = "3D axis span too short"
        return detection
    # Check that samples are approximately distributed along a 3D line.
    residual = np.linalg.norm(
        (array - array.mean(axis=0)) -
        np.outer((array - array.mean(axis=0)) @ axis, axis), axis=1
    )
    if float(np.median(residual)) > 0.008:
        detection.grasp_status = "Handle 3D axis samples inconsistent"
        return detection

    camera_ray = p_surface / np.linalg.norm(p_surface)
    radial_view = camera_ray - np.dot(camera_ray, axis) * axis
    norm = float(np.linalg.norm(radial_view))
    if norm < 0.40:
        detection.grasp_status = "Nearly end-on view: geometry ambiguous"
        return detection
    radial_view = radial_view / norm

    # Local center estimate: behind the visible surface along cylinder radius.
    # This is NOT the center of the hinge and NOT an exact cylinder fit.
    p_center = p_surface + (handle_diameter_m / 2.0) * radial_view
    detection.grasp_xyz_camera_m = tuple(float(v) for v in p_center)
    detection.handle_axis_camera = tuple(float(v) for v in axis)
    detection.grasp_status = "Approximate 3D center (verify before grasp)"
    return detection


# -----------------------------------------------------------------------------
# New feature 2: load T_tcp_cam and transform camera point into robot base
# -----------------------------------------------------------------------------

def load_handeye_matrix(
    path: Path, *, translation_unit: str = "m", invert: bool = False
) -> np.ndarray:
    """Load a 4x4 (or 3x4) rigid transform in row-major text format.

    T_tcp_cam convention: P_tcp = T_tcp_cam @ P_camera.
    It must refer to the color optical frame used for deprojection.
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"Hand-eye matrix not found: {path}\n"
            "Place handeye_data/T_tcp_cam.txt beside this script's directory, "
            "or pass --handeye PATH."
        )
    try:
        text = path.read_text(encoding="utf-8-sig")
        # Supports np.savetxt, comma-separated rows and numpy-style [[...]] prints.
        rows = []
        for line in text.splitlines():
            line = line.split('#', 1)[0].strip().replace('[', ' ').replace(']', ' ')
            if not line:
                continue
            cols = line.replace(',', ' ').replace(';', ' ').split()
            rows.append([float(x) for x in cols])
        matrix = np.asarray(rows, dtype=float)
    except (ValueError, UnicodeError) as exc:
        raise ValueError(f"Invalid numeric hand-eye matrix in {path}: {exc}") from exc
    if matrix.shape == (3, 4):
        matrix = np.vstack((matrix, [0.0, 0.0, 0.0, 1.0]))
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f"Expected finite 4x4 or 3x4 hand-eye matrix; got {matrix.shape}")
    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-5):
        raise ValueError("Hand-eye last row must be [0, 0, 0, 1]")
    R = matrix[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=0.025) or abs(np.linalg.det(R) - 1) > 0.025:
        raise ValueError("Hand-eye rotation not orthonormal; check file and matrix format")
    if translation_unit == "mm":
        matrix[:3, 3] /= 1000.0
    elif translation_unit != "m":
        raise ValueError("translation_unit must be 'm' or 'mm'")
    if np.linalg.norm(matrix[:3, 3]) > 2.0:
        raise ValueError(
            "Hand-eye translation > 2m: likely millimeters. "
            "Use --handeye-unit mm if file contains mm, check matrix direction."
        )
    if invert:
        matrix = np.linalg.inv(matrix)
    return matrix


def pose6_to_transform(pose6: np.ndarray | list[float]) -> np.ndarray:
    """UR getActualTCPPose: XYZ meters, rotation vector RX RY RZ radians."""
    p = np.asarray(pose6, dtype=float)
    if p.shape != (6,) or not np.isfinite(p).all():
        raise ValueError("UR TCP pose must contain six finite numbers")
    transform = np.eye(4)
    transform[:3, :3] = cv2.Rodrigues(p[3:6].reshape(3, 1))[0]
    transform[:3, 3] = p[:3]
    return transform


def camera_to_robot_base(
    xyz_camera_m: tuple[float, float, float] | np.ndarray,
    tcp_pose6: tuple[float, ...] | np.ndarray,
    T_tcp_cam: np.ndarray,
) -> tuple[float, float, float]:
    """P_base = T_base_TCP @ T_TCP_camera @ P_camera.

    REQUIRES UR active TCP to match the grasp TCP used for hand-eye calibration.
    tcp_pose6 must be measured with the camera stationary at image acquisition.
    """
    p = np.asarray(xyz_camera_m, dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError("Camera point must contain 3 finite values")
    if np.asarray(T_tcp_cam).shape != (4, 4):
        raise ValueError("T_tcp_cam must be 4x4")
    T_base_tcp = pose6_to_transform(tcp_pose6)
    p_base = T_base_tcp @ T_tcp_cam @ np.r_[p, 1.0]
    return tuple(float(v) for v in p_base[:3])


class StabilityTracker:
    """Classify recent observations as stable; never backfill absent depth."""

    def __init__(self, window: int = 8, threshold_px: float = 3.0,
                 threshold_depth_m: float = 0.012,
                 threshold_angle_deg: float = 4.0):
        self.samples = deque(maxlen=window)
        self.threshold_px = threshold_px
        self.threshold_depth_m = threshold_depth_m
        self.threshold_angle_deg = threshold_angle_deg

    def reset(self) -> None:
        self.samples.clear()

    def update(self, detection: Optional[Detection]) -> bool:
        if detection is None or detection.surface_xyz_m is None:
            self.reset()
            return False
        # Estimate change against recent observation; reset on big jump.
        now = np.array(detection.center)
        if self.samples:
            prev = np.array(self.samples[-1][:2])
            if np.linalg.norm(now - prev) > 50:
                self.reset()
        z = detection.surface_xyz_m[2]
        self.samples.append((now[0], now[1], z, detection.angle_deg))
        if len(self.samples) < self.samples.maxlen:
            return False
        v = np.asarray(self.samples)
        deviation_px = np.sqrt(np.max(np.sum((v[:, :2] - v[:, :2].mean(axis=0)) ** 2, axis=1)))
        depth_span = float(np.max(v[:, 2]) - np.min(v[:, 2]))
        # Axial orientation: 179 deg and 1 deg represent ~2 deg apart.
        phase = np.exp(2j * np.deg2rad(v[:, 3]))
        mean_phase = np.angle(phase.mean())
        angle_error = np.abs(np.angle(phase * np.exp(-1j * mean_phase))) / 2
        angle_span = np.degrees(float(np.max(angle_error)))
        stable = (
            deviation_px <= self.threshold_px
            and depth_span <= self.threshold_depth_m
            and angle_span <= self.threshold_angle_deg
        )
        return bool(stable)


def draw_overlay(image: np.ndarray, detection: Optional[Detection],
                 roi: Optional[tuple[int, int, int, int]],
                 *, image_only: bool = False, handeye_loaded: bool = False,
                 robot_connected: bool = False) -> np.ndarray:
    """Keep the RGB image unobstructed; place all text in a RIGHT SIDE PANEL.

    This function also supports offline --image mode and saved snapshots.
    Only the ROI, detected contour, a short PCA line and a crosshair are drawn
    on the camera image, so the original scene remains easy to inspect.
    """
    camera = image.copy()
    height, width = camera.shape[:2]
    selection = clipped_roi(roi, width, height)
    if selection is not None:
        x, y, rw, rh = selection
        cv2.rectangle(camera, (x, y), (x + rw, y + rh), (230, 170, 45), 1)

    if detection is not None:
        cv2.drawContours(camera, [detection.contour], -1, (60, 225, 65), 2)
        u, v = (int(round(c)) for c in detection.center)
        angle = np.deg2rad(detection.angle_deg)
        dx, dy = float(np.cos(angle)), float(np.sin(angle))
        arm = 30
        cv2.line(camera,
                 (int(u - arm * dx), int(v - arm * dy)),
                 (int(u + arm * dx), int(v + arm * dy)),
                 (0, 235, 245), 1, cv2.LINE_AA)
        cv2.drawMarker(camera, (u, v), (250, 140, 25),
                       cv2.MARKER_CROSS, 12, 2, cv2.LINE_AA)

    # Panel is beside the camera image, NOT translucent over the image.
    panel = np.full((height, PANEL_WIDTH, 3), (34, 33, 30), dtype=np.uint8)
    text_fg = (229, 232, 237)
    text_muted = (175, 180, 190)
    good = (110, 224, 130)
    warn = (65, 203, 249)
    accent = (239, 186, 82)

    def label(text: str, y: int, *, color=text_fg, scale=0.49,
              weight=1, x=15) -> None:
        cv2.putText(panel, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, weight, cv2.LINE_AA)

    def divider(y: int) -> None:
        cv2.line(panel, (13, y), (PANEL_WIDTH - 13, y),
                 (77, 74, 69), 1, cv2.LINE_AA)

    def xyz(point: Optional[tuple[float, float, float]], start_y: int) -> None:
        if point is None:
            label("Not available", start_y, color=text_muted)
            return
        x, y, z = point
        label(f"X {x:+.4f}    Y {y:+.4f}", start_y, color=text_fg, scale=0.50)
        label(f"Z {z:+.4f} m", start_y + 21, color=text_fg, scale=0.50)

    def short_status(text: str, start_y: int, *, color=text_muted) -> None:
        """Two short lines instead of letting long errors spill into camera."""
        # Split at word boundaries; always constrain to panel width.
        words = str(text).replace("_", " ").split()
        lines = []
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if len(candidate) <= 35:
                current = candidate
            else:
                if current:
                    lines.append(current)
                current = word[:35]
        if current:
            lines.append(current)
        for i, line in enumerate(lines[:2]):
            label(line, start_y + i * 19, color=color, scale=0.44)

    label("RED HANDLE", 27, color=accent, scale=0.69, weight=2)
    label("DETECTION / COORDINATES", 45, color=text_muted, scale=0.40)
    divider(56)

    if detection is None:
        label("NO TARGET", 81, color=warn, scale=0.60, weight=2)
        label("Pixel: -", 106, color=text_muted)
        label("2D axis: -", 127, color=text_muted)
    else:
        label("STABLE" if detection.stable else "TRACKING",
              81, color=good if detection.stable else warn,
              scale=0.60, weight=2)
        u, v = detection.center
        label(f"Pixel: ({u:.0f}, {v:.0f})", 106)
        label(f"2D axis: {detection.angle_deg:.1f} deg", 127)

    divider(141)
    label("VISIBLE SURFACE  /  CAM", 163, color=accent, scale=0.46)
    xyz(detection.surface_xyz_m if detection is not None else None, 186)

    divider(224)
    label("GRASP CENTER  /  CAM", 246, color=accent, scale=0.46)
    if detection is not None and detection.grasp_xyz_camera_m is not None:
        xyz(detection.grasp_xyz_camera_m, 269)
    elif detection is not None:
        if detection.surface_xyz_m is not None and detection.grasp_status.startswith("Surface only"):
            short_status("Set --handle-diameter-mm to estimate center", 269, color=warn)
        else:
            short_status(detection.grasp_status, 269, color=warn)
    else:
        label("Not available", 269, color=text_muted)

    divider(312)
    label("GRASP CENTER  /  BASE", 334, color=accent, scale=0.46)
    if detection is not None and detection.grasp_xyz_base_m is not None:
        xyz(detection.grasp_xyz_base_m, 356)
    elif image_only:
        short_status("Photo mode: no depth or robot pose", 356)
    elif detection is None:
        short_status("No detected target", 356)
    elif detection.grasp_xyz_camera_m is None:
        short_status("Requires 3D center estimate", 356)
    elif not handeye_loaded:
        short_status("Hand-eye matrix missing / invalid", 356, color=warn)
    elif not robot_connected:
        short_status("Use --robot-ip for live base XYZ", 356, color=warn)
    else:
        short_status(detection.base_status, 356, color=warn)

    # Keep connection/calibration diagnostics visible even with quiet terminal.
    if height >= 470 and not image_only:
        he = "OK" if handeye_loaded else "MISSING"
        ur = "READY" if robot_connected else "OFFLINE"
        label(f"Hand-eye: {he}    RTDE: {ur}", 401,
              color=text_muted if handeye_loaded and robot_connected else warn,
              scale=0.42)

    # Footer stays at the bottom and never covers the camera image.
    footer = height - 47
    if footer > 397:
        divider(footer - 12)
        label("Q / ESC   Exit      R   ROI", footer + 8,
              color=text_muted, scale=0.43)
        label("C   Clear     S   Save     M   Mask", footer + 28,
              color=text_muted, scale=0.40)

    return np.hstack((camera, panel))


def save_sample(out_dir: Path, display_bgr: np.ndarray,
                detection: Optional[Detection],
                roi: Optional[tuple[int, int, int, int]]) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = datetime.now().strftime("red_handle_%Y%m%d_%H%M%S_%f")
    img_path = out_dir / f"{stem}.png"
    json_path = out_dir / f"{stem}.json"
    if not cv2.imwrite(str(img_path), display_bgr):
        raise OSError(f"Failed to save image: {img_path}")
    data = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "roi_xywh": list(roi) if roi else None,
        "detected": detection is not None,
        "center_pixel_uv": list(detection.center) if detection else None,
        "axis_angle_deg_0_to_180": detection.angle_deg if detection else None,
        "surface_xyz_camera_m": list(detection.surface_xyz_m)
        if detection and detection.surface_xyz_m is not None else None,
        "depth_valid_pixels": detection.valid_depth_pixels if detection else 0,
        "estimated_grasp_center_xyz_camera_m": list(detection.grasp_xyz_camera_m)
        if detection and detection.grasp_xyz_camera_m is not None else None,
        "estimated_grasp_center_xyz_base_m": list(detection.grasp_xyz_base_m)
        if detection and detection.grasp_xyz_base_m is not None else None,
        "handle_axis_camera_unit": list(detection.handle_axis_camera)
        if detection and detection.handle_axis_camera is not None else None,
        "tcp_pose_used_xyz_rotvec": list(detection.tcp_pose_used)
        if detection and detection.tcp_pose_used is not None else None,
        "grasp_geometry_status": detection.grasp_status if detection else None,
        "base_transform_status": detection.base_status if detection else None,
        "stable": detection.stable if detection else False,
        "note": "Center is a SINGLE-VIEW CYLINDER APPROXIMATION, NOT verified grasp pose; no movement commands.",
    }
    json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return img_path, json_path


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="D435i red handle HSV/PCA detection, safe vision-only prototype."
    )
    parser.add_argument("--image", type=Path, help="Test a still photo instead of opening D435i")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--roi", type=parse_roi, default=None,
                        help="Optional full-frame ROI: x,y,w,h; or select using R in the GUI")
    parser.add_argument("--min-area", type=float, default=120)
    parser.add_argument("--min-aspect", type=float, default=1.35)
    parser.add_argument("--print-interval", type=float, default=0.0,
                        help="Seconds between optional terminal status lines; 0 (default) is quiet")
    parser.add_argument("--show-mask", action="store_true",
                        help="Open the binary red-mask window initially; press M to toggle")
    parser.add_argument("--min-depth", type=float, default=0.12, help="Minimum usable depth in meters")
    parser.add_argument("--max-depth", type=float, default=2.0, help="Maximum usable depth in meters")
    parser.add_argument("--save-dir", type=Path, default=Path("red_handle_captures"))
    parser.add_argument("--handle-diameter-mm", type=float, default=None,
                        help="MEASURED red plastic handle diameter at chosen gripping section, in mm. "
                             "If absent, reports surface ONLY, not a grasp center.")
    parser.add_argument("--handeye", type=Path,
                        default=Path(__file__).resolve().parent / "handeye_data" / "T_tcp_cam.txt",
                        help="4x4 T_tcp_cam text file; default beside script in handeye_data/")
    parser.add_argument("--handeye-unit", choices=("m", "mm"), default="m",
                        help="Translation unit stored in T_tcp_cam.txt (default m)")
    parser.add_argument("--invert-handeye", action="store_true",
                        help="Only if file contains ^camera T_TCP rather than ^TCP T_camera")
    parser.add_argument("--robot-ip", type=str, default=None,
                        help="Read-only UR5e RTDE receive connection for current grasp TCP pose")
    parser.add_argument("--rtde-freq", type=float, default=50.0,
                        help="Receive frequency in Hz (default 50, to avoid unstable fast RTDE links)")
    parser.add_argument("--tcp-pose", type=float, nargs=6, metavar=("X", "Y", "Z", "RX", "RY", "RZ"),
                        help="STATIC test pose (m, rotation vector rad); never use when UR is moving")
    args = parser.parse_args()
    if (args.width <= 0 or args.height <= 0 or args.fps <= 0
            or args.min_area <= 0 or args.min_aspect < 1.0
            or args.print_interval < 0 or args.min_depth <= 0
            or args.max_depth <= args.min_depth
            or (args.handle_diameter_mm is not None and
                not (2 <= args.handle_diameter_mm <= 80))
            or args.rtde_freq <= 0):
        parser.error("Invalid resolution, FPS, thresholds, print interval or depth limits")
    if args.robot_ip and args.tcp_pose is not None:
        parser.error("--robot-ip and --tcp-pose cannot be used together")
    return args


def run_image(args: argparse.Namespace) -> int:
    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        print(f"[ERROR] Cannot read image: {args.image}")
        return 1
    detection, _ = detect_red_handle(
        image, roi=args.roi, min_area=args.min_area, min_aspect=args.min_aspect
    )
    display = draw_overlay(image, detection, args.roi, image_only=True)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.save_dir / f"{args.image.stem}_detected.png"
    if not cv2.imwrite(str(output_path), display):
        print(f"[ERROR] Could not save {output_path}")
        return 1
    if detection:
        print(f"[OK] Center px: {tuple(round(v, 1) for v in detection.center)}; "
              f"axis: {detection.angle_deg:.1f} deg; area: {detection.area_px:.0f} px2")
    else:
        print("[INFO] No suitable red handle found. Try adjusting ROI/thresholds.")
    print(f"[INFO] Annotated photo: {output_path}")
    return 0 if detection else 2


def run_camera(args: argparse.Namespace) -> int:
    try:
        import pyrealsense2 as rs
    except ImportError:
        print("[ERROR] Missing pyrealsense2; install the RealSense Python SDK")
        return 1

    # The hand-eye file can exist without a robot connection; display camera
    # coordinates even if the file is missing, but never fake robot-base XYZ.
    T_tcp_cam = None
    try:
        T_tcp_cam = load_handeye_matrix(
            args.handeye, translation_unit=args.handeye_unit,
            invert=args.invert_handeye
        )
    except (OSError, ValueError) as exc:
        # One concise warning; per-frame status remains in the side panel.
        print(f"[WARN] Hand-eye unavailable ({args.handeye.name}); BASE XYZ disabled.")

    rtde_r = None
    if args.robot_ip:
        try:
            from rtde_receive import RTDEReceiveInterface
            rtde_r = RTDEReceiveInterface(args.robot_ip, args.rtde_freq)
        except (ImportError, RuntimeError, OSError) as exc:
            print(f"[WARN] RTDE receive unavailable: {exc}")
            rtde_r = None
    if args.tcp_pose is not None:
        print("[WARN] Static --tcp-pose: use only while robot and camera are stationary.")

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    config.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)
    started = False
    roi = args.roi
    tracker = StabilityTracker()
    last_print = time.monotonic()
    consecutive_errors = 0
    frame_display = None
    detection = None
    try:
        profile = pipeline.start(config)
        started = True
        depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
        align = rs.align(rs.stream.color)
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        mask_visible = bool(args.show_mask)
        if mask_visible:
            cv2.namedWindow(MASK_WINDOW, cv2.WINDOW_NORMAL)
        print("[INFO] D435i running | Q/ESC exit | R ROI | C clear | S save | M mask")

        while True:
            try:
                frames = pipeline.wait_for_frames(timeout_ms=1200)
                aligned = align.process(frames)
                color_frame = aligned.get_color_frame()
                depth_frame = aligned.get_depth_frame()
                if not color_frame or not depth_frame:
                    continue
                consecutive_errors = 0
            except RuntimeError as exc:
                consecutive_errors += 1
                if consecutive_errors >= 5:
                    raise RuntimeError("Repeated camera frame failures") from exc
                continue

            bgr = np.asanyarray(color_frame.get_data())
            depth_raw = np.asanyarray(depth_frame.get_data())
            detection, binary = detect_red_handle(
                bgr, roi=roi, min_area=args.min_area, min_aspect=args.min_aspect
            )
            if detection is not None:
                # Aligned depth is in the COLOR image coordinate system;
                # use aligned frame intrinsics (not the native depth profile).
                intrinsics = depth_frame.profile.as_video_stream_profile().intrinsics
                detection = estimate_grasp_center_3d(
                    detection, depth_raw, depth_scale, intrinsics,
                    (args.handle_diameter_mm / 1000.0
                     if args.handle_diameter_mm is not None else None),
                    min_depth=args.min_depth, max_depth=args.max_depth,
                    deproject_fn=rs.rs2_deproject_pixel_to_point,
                )
                detection.stable = tracker.update(detection)
                detection.base_status = "Hand-eye file missing/invalid" if T_tcp_cam is None else "No live TCP pose"

                if detection.grasp_xyz_camera_m is None:
                    detection.base_status = "No 3D grasp-center estimate"
                elif T_tcp_cam is not None:
                    pose = None
                    is_stationary = False
                    if args.tcp_pose is not None:
                        pose = args.tcp_pose
                        is_stationary = True  # user-provided static snapshot
                    elif rtde_r is not None:
                        try:
                            pose = rtde_r.getActualTCPPose()
                            speed = np.asarray(rtde_r.getActualTCPSpeed(), dtype=float)
                            if len(speed) == 6 and np.isfinite(speed).all():
                                is_stationary = (np.linalg.norm(speed[:3]) < 0.004 and
                                                 np.linalg.norm(speed[3:]) < 0.04)
                        except (RuntimeError, OSError) as exc:
                            detection.base_status = "RTDE read failed"
                            # Do not reuse a stale TCP pose.
                            if args.print_interval and time.monotonic() - last_print >= args.print_interval:
                                print(f"[WARN] RTDE read failed: {exc}")
                    if pose is not None and is_stationary:
                        try:
                            detection.grasp_xyz_base_m = camera_to_robot_base(
                                detection.grasp_xyz_camera_m, pose, T_tcp_cam
                            )
                            detection.tcp_pose_used = tuple(float(v) for v in pose)
                            detection.base_status = ("Static TCP test pose" if args.tcp_pose is not None
                                                     else "Live RTDE pose (robot stationary)")
                        except (ValueError, cv2.error):
                            detection.base_status = "Invalid TCP pose / transform"
                    elif pose is not None:
                        detection.base_status = "Robot moving: base calculation withheld"
            else:
                tracker.reset()

            frame_display = draw_overlay(
                bgr, detection, roi, handeye_loaded=(T_tcp_cam is not None),
                robot_connected=(rtde_r is not None or args.tcp_pose is not None)
            )
            cv2.imshow(WINDOW, frame_display)
            if mask_visible:
                cv2.imshow(MASK_WINDOW, binary)
            now = time.monotonic()
            if args.print_interval > 0 and now - last_print >= args.print_interval:
                last_print = now
                if detection is None:
                    print("[VISION] No red handle detected")
                elif detection.grasp_xyz_camera_m is None:
                    surf = ("-" if detection.surface_xyz_m is None else
                            ",".join(f"{v:+.4f}" for v in detection.surface_xyz_m))
                    print(f"[VISION] uv=({detection.center[0]:.0f},{detection.center[1]:.0f}) "
                          f"surface_CAM=({surf})m center=N/A")
                else:
                    base = ("none" if detection.grasp_xyz_base_m is None else
                            ",".join(f"{v:+.4f}" for v in detection.grasp_xyz_base_m))
                    print(f"[VISION] CENTER_CAM=({','.join(f'{v:+.4f}' for v in detection.grasp_xyz_camera_m)})m "
                          f"CENTER_BASE=({base})m stable={detection.stable} "
                          f"({detection.base_status})")

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q'), 27):
                break
            if key in (ord('r'), ord('R')):
                name = "Select ROI - ENTER accept / ESC cancel"
                selected = cv2.selectROI(name, bgr, showCrosshair=True, fromCenter=False)
                cv2.destroyWindow(name)
                if selected[2] > 0 and selected[3] > 0:
                    roi = tuple(int(v) for v in selected)
                    tracker.reset()
            if key in (ord('c'), ord('C')):
                roi = None
                tracker.reset()
            if key in (ord('m'), ord('M')):
                mask_visible = not mask_visible
                if mask_visible:
                    cv2.namedWindow(MASK_WINDOW, cv2.WINDOW_NORMAL)
                else:
                    try:
                        cv2.destroyWindow(MASK_WINDOW)
                    except cv2.error:
                        pass
            if key in (ord('s'), ord('S')) and frame_display is not None:
                try:
                    img, meta = save_sample(args.save_dir, frame_display, detection, roi)
                    print(f"[SAVED] {img}  {meta}")
                except (OSError, ValueError) as exc:
                    print(f"[WARN] Save failed: {exc}")

    except (RuntimeError, cv2.error) as exc:
        print(f"[ERROR] Camera/GUI problem: {exc}")
        return 1
    except KeyboardInterrupt:
        pass
    finally:
        if started:
            try:
                pipeline.stop()
            except RuntimeError:
                pass
        if rtde_r is not None:
            try:
                rtde_r.disconnect()
            except (AttributeError, RuntimeError):
                pass
        cv2.destroyAllWindows()
    return 0


def main() -> int:
    args = get_args()
    if args.image is not None:
        return run_image(args)
    return run_camera(args)


if __name__ == "__main__":
    raise SystemExit(main())
