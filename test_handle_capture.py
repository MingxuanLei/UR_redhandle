"""Offline capture tests. No camera, CAN, dashboard or RTDE connections."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import cv2
import handle_capture_io as store
import record_handle_motion as rec


class FakeReader:
    ip = "192.0.2.1"

    def __init__(self, samples):
        self.samples = samples
        self.last_ns = samples[-1].host_ns

    def drain(self):
        batch, self.samples = self.samples, []
        return batch


def replay_capture(path, output):
    """Feed a legacy take through the live recorder, exclusively into a test directory."""
    meta = store.metadata(path)
    frames = store.csv_rows(path / "frames.csv")
    samples = []
    for row in store.csv_rows(path / "robot_state.csv"):
        ns, ts, *state = [row[k] for k in rec.ROBOT_COLUMNS]
        v = tuple(map(float, state))
        samples.append(rec.RobotSample(int(ns), float(ts), v[:6], v[6:12], v[12:]))
    robot = FakeReader(samples)
    robot.ip = meta["robot"]["ip"]
    mount = {k: v for k, v in meta["mounting"].items() if not k.startswith("reference_") and k != "T_base_cam"}
    take = rec.Recording(output, meta["direction"], meta["camera"], mount, robot, fixture_id=meta["fixture_id"])
    try:
        with store.FrameReader(path, meta, frames) as images:
            for i, row in enumerate(frames):
                take.append(rec.Frame(
                    images.read(i), images.read(i, True), int(row["host_monotonic_ns"]),
                    int(row["color_frame_number"]), int(row["depth_frame_number"]),
                    float(row["color_timestamp_ms"]), float(row["depth_timestamp_ms"]),
                    row["color_timestamp_domain"], row["depth_timestamp_domain"]))
        for row in store.csv_rows(path / "events.csv"):
            take.mark(int(row["frame_index"]), row["label"])
    except Exception as exc:
        take.finish("error", str(exc))
        raise
    take.finish("complete")
    return take.directory


class CaptureTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.root = Path(temp.name)
        self.addCleanup(temp.cleanup)
        self.cam = dict(width=64, height=48, depth_scale_m_per_unit=0.001, color_fps=30)
        self.mount = dict(T_tcp_cam=np.eye(4).tolist())
        self.zero = (0.,)*6
        self.samples = [rec.RobotSample(i*33_000_000, i*.033, self.zero, self.zero, self.zero)
                        for i in range(60) if i != 20]

    def create(self, robot=True, status="complete"):
        r = rec.Recording(self.root, "A_to_B", self.cam, self.mount,
                          FakeReader(self.samples) if robot else None, fixture_id="F_test")
        color = np.zeros((48, 64, 3), np.uint8)
        depth = np.zeros((48, 64), np.uint16)
        for i in range(60):
            color[:] = (i, 127, 255)
            depth[0] = 65535-i
            r.append(rec.Frame(color, depth, i*33_000_000, i+1, i+3, i*33., i*33.+1, "rgb", "z"))
            if i == 10:
                r.mark(i, "A")
                r.mark(i, "intermediate")
        r.finish(status)
        self.assertEqual({x.name for x in r.directory.iterdir()}, set(store.FILES))
        return r.directory

    def test_color_codec(self):
        rng = np.random.default_rng(82)
        for height, width in ((1, 1), (7, 15), (480, 640)):
            bgr = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
            bgr[0, 0] = (0, 255, 0)
            payload = store.encode_color(bgr)
            np.testing.assert_array_equal(store.decode_color(payload, height, width), bgr)
            with self.assertRaises(ValueError):
                store.decode_color(payload, height, width + 1)
            with self.assertRaises(ValueError):
                store.decode_color(payload[:8], height, width)

    def test_unencoded_v3_compatibility(self):
        path = self.create()
        meta = store.metadata(path)
        self.assertEqual(meta.pop("color_encoding"), store.COLOR_ENCODING)
        (path / store.PARAMS).write_text(json.dumps(meta), encoding="utf8")
        bgr = np.full((48, 64, 3), (11, 201, 248), dtype=np.uint8)
        np.savez_compressed(path / store.RGB, take_id=meta["take_id"],
                            **{store.frame_key(i, False): bgr for i in range(60)})
        m, rows, *_ = store.read_capture(path, "A_to_B")
        with store.FrameReader(path, m, rows) as reader:
            np.testing.assert_array_equal(reader.read(59), bgr)
            self.assertEqual(reader.read(59, True)[0, 0], 65535-59)
            m["color_encoding"] = "unknown"
            with self.assertRaises(ValueError):
                reader.read(59)

    def test_roundtrip(self):
        path = self.create()
        meta, frames, sync, _, _ = store.read_capture(path, "A_to_B")
        self.assertEqual(meta["robot"]["matched_frames"], 59)
        self.assertEqual(meta["color_encoding"], store.COLOR_ENCODING)
        with np.load(path / store.RGB, allow_pickle=False) as rgb:
            self.assertEqual(rgb[store.frame_key(0, False)].ndim, 1)
        self.assertNotIn(20, sync)
        self.assertEqual(json.loads(frames[10]["events"]), ["A", "intermediate"])
        self.assertEqual(frames[20]["sync_ok"], "0")
        self.assertEqual(int(frames[21]["sample_index"]), 20)
        self.assertEqual(frames[42]["depth_timestamp_domain"], "z")
        with store.FrameReader(path, meta, frames) as images:
            for i in (59, 15, 0):
                np.testing.assert_array_equal(images.read(i)[0, 0], [i, 127, 255])
                self.assertEqual(images.read(i, True)[0, 3], 65535-i)
                self.assertEqual(images.read(i, True)[1, 3], 0)
        for name in ("RGB.mp4", "Depth.mp4"):
            video = cv2.VideoCapture(str(path / name))
            try:
                self.assertEqual(sum(video.read()[0] for _ in range(61)), 60)
            finally:
                video.release()
        with self.assertRaises(ValueError):
            store.read_capture(path, "B_to_A")

    def test_camera_only(self):
        path = self.create(robot=False)
        with np.load(path / store.ROBOT, allow_pickle=False) as data:
            self.assertEqual(data["actual_tcp_pose"].shape, (0, 6))
        with self.assertRaisesRegex(ValueError, "UR"):
            store.read_capture(path, "A_to_B")

    def test_interrupted_and_mixed(self):
        first = self.create(status="interrupted")
        with self.assertRaisesRegex(ValueError, "interrupted"):
            store.read_capture(first, "A_to_B")
        other = self.create()
        (other / store.DEPTH).write_bytes((first / store.DEPTH).read_bytes())
        with self.assertRaisesRegex(ValueError, "同一次"):
            store.read_capture(other, "A_to_B")

    def test_bad_ur_match(self):
        path = self.create()
        index = path / store.TIMES
        rows = index.read_text(encoding="utf8").splitlines()
        cols = rows[1].split(",")
        cols[rows[0].split(",").index("sample_index")] = "1"
        rows[1] = ",".join(cols)
        index.write_text("\n".join(rows) + "\n", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "时间戳"):
            store.read_capture(path, "A_to_B")

    def test_failure(self):
        with patch.object(rec.Recording, "_check_videos", side_effect=OSError("bad video")):
            with self.assertRaises(OSError):
                self.create()
        self.assertEqual(store.metadata(next(self.root.iterdir()))["status"], "error")


class LegacyTests(unittest.TestCase):
    def test_legacy_roundtrip(self):
        # Optional, reproducible check against the original fixed-fixture recordings.
        from types import SimpleNamespace
        from fit_handle_motion_3d import extract, fit_take
        path = rec.DEFAULT_OUTPUT.parent / "handle_motion_results/fit_20261225_164347_787873/models.json"
        sources = [rec.DEFAULT_OUTPUT / name for name in (
            "20261225_164252_525246_A_to_B", "20261225_164307_802010_B_to_A")]
        if not path.is_file() or not all((p / "session.json").is_file() for p in sources):
            self.skipTest("original local PNG captures unavailable")
        reference = json.loads(path.read_text(encoding="utf8"))
        args = SimpleNamespace(roi=reference["roi_xywh"], seed=reference["image_sorting_seed_px"],
                               patch=reference["proximal_red_pixels"], saturation_min=reference["saturation_min"])
        with TemporaryDirectory() as tmp:
            for old in sources:
                direction = store.metadata(old)["direction"]
                new = replay_capture(old, Path(tmp))
                self.assertEqual({p.name for p in new.iterdir()}, set(store.FILES))
                m1, f1, sync1, _, _ = store.read_capture(old, direction)
                m2, f2, sync2, _, _ = store.read_capture(new, direction)
                self.assertEqual(set(sync1), set(sync2))
                with store.FrameReader(old, m1, f1) as src, store.FrameReader(new, m2, f2) as dst:
                    for i in range(len(f1)):
                        for depth in (False, True):
                            self.assertTrue(np.array_equal(src.read(i, depth), dst.read(i, depth)))
                        self.assertEqual(sync1[i]["sample_index"], f2[i]["sample_index"])
                take = extract(new, direction, args)
                for feature in ("proximal", "centroid"):
                    r = reference[feature][direction]
                    m = fit_take(take, feature)
                    np.testing.assert_allclose(m["center"], r["center_base_mm"], atol=1e-6, rtol=0)
                    self.assertAlmostEqual(m["radius"], r["radius_mm"], places=6)
                    self.assertAlmostEqual(np.degrees(m["sweep"]), r["signed_sweep_deg"], places=6)


if __name__ == "__main__":
    unittest.main()
