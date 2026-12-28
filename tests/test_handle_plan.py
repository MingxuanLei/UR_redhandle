"""本地离线回归检查。python -B -m unittest tests.test_handle_plan -v，不导入设备控制器。"""

import json
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

import handle_plan as p
import handle_task
from handle_kinematics import forward, near_ik, pose_matrix, rigid_targets
from handle_axis import joint_circle


class MathChecks(unittest.TestCase):
    def test_axis_and_pose(self):
        a = np.eye(4)
        a[:3, 3] = [0.2, 0.1, 0.4]
        out = rigid_targets(a, np.array([0.1, 0.1, 0.2]), np.array([0.0, 0.0, 1.0]), [0.0, np.pi / 2])
        np.testing.assert_allclose(out[0], a)
        np.testing.assert_allclose(out[1, :3, 3], [0.1, 0.2, 0.4])
        np.testing.assert_allclose(out[1, :3, 0], [0, 1, 0], atol=1e-12)

    def test_jacobian_with_offset(self):
        q = np.array([-0.9, -1.3, -2.1, 0.5, 1.5, 0.2])
        tool = pose_matrix([0.01, 0.03, 0.15, 0, 0.15, 0])
        a, j, _ = forward(q, tool)
        for i in range(6):
            b = forward(q + np.eye(6)[i] * 1e-7, tool)[0]
            e = np.r_[b[:3, 3] - a[:3, 3], Rotation.from_matrix(b[:3, :3] @ a[:3, :3].T).as_rotvec()]
            np.testing.assert_allclose(e / 1e-7, j[:, i], atol=2e-7)
        q2 = near_ik(a, q + 0.01, tool)
        np.testing.assert_allclose(q2, q, atol=1e-7)

    def test_two_direction_circle(self):
        theta = np.linspace(0, np.pi / 3, 20)
        points = np.c_[5 + 80 * np.cos(theta), -4 + 80 * np.sin(theta), np.full(20, 12.0)]
        ends = [points[[0, -1]]] * 2
        model = joint_circle(
            [points, points[::-1]], ends, dict(axis=[0, 0, 1], center_mm=[5, -3, 10], radius_mm=79)
        )
        self.assertAlmostEqual(model["angle_deg"], 60, places=5)
        np.testing.assert_allclose(model["center_mm"], [5, -4, 12], atol=1e-5)

    def test_invalid_settings(self):
        for cfg in (
            p.Settings(duration=0),
            p.Settings(interval_ms=1),
            p.Settings(mode="other"),
            p.Settings(speed_limit=float("nan")),
        ):
            with self.assertRaises(ValueError):
                cfg.validate()


class ExperimentChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not all(x.is_file() for x in p.EXAMPLE):
            raise unittest.SkipTest("原始实验未保留在默认位置")
        cls.i = p.identify(*p.EXAMPLE)
        if not cls.i["user_confirmed_pair"]:
            raise unittest.SkipTest("原始实验文件已变更")
        cls.data = p.inspect_pair(cls.i)
        cls.output = p.generate(cls.data)

    def test_confirmation_and_stability(self):
        self.assertEqual(self.i["kind"], "ordinary")
        self.assertNotEqual(self.i["model_id"], self.i["teach_id"])
        self.assertEqual(self.data["grasp"]["reference_index"], 1796)
        with self.assertRaises(ValueError):
            handle_task.grasp_info(p.EXAMPLE[1], "A", self.i["teach_id"])
        with self.assertRaises(ValueError):
            p.inspect_pair(self.i, 14.4)
        with self.assertRaisesRegex(ValueError, "静止检查"):
            p.inspect_pair(self.i, 7.5, True)
        with self.assertRaises(ValueError):
            p.inspect_pair(self.i, 19, True)

    def test_offline(self):
        a = self.output["arrays"]
        r = self.output["report"]
        self.assertFalse(r["executable"])
        self.assertFalse(r["collision_checked"])
        self.assertTrue(r["kinematic_screen_passed"])
        self.assertEqual(len(a["time_s"]), 751)
        np.testing.assert_allclose(a["q_rad"][0], self.data["qa"])
        np.testing.assert_allclose(a["fk_base_tcp_m"], a["target_base_tcp_m"], atol=1e-8)
        self.assertLess(np.max(np.abs(np.diff(a["q_rad"], axis=0))), 0.01)
        self.assertTrue(np.all(np.diff(a["theta_rad"]) >= 0))
        self.assertLess(np.ptp(a["opening_reference"]), 1e-10)
        self.assertAlmostEqual(r["axis"]["models"]["joint_proximal"]["angle_deg"], 47.4454, places=2)
        self.assertGreater(max(r["axis"]["feature_angle_gaps_deg"]), 8)
        self.assertGreater(r["axis"]["proximal_tcp_disagreement_mm"], 7)

    def test_limit_warning(self):
        other = p.generate(self.data, p.Settings(mode="joint_centroid", interval_ms=20, speed_limit=0.01))
        self.assertIn("关节速度", other["report"]["checks_failed"])
        self.assertFalse(other["report"]["kinematic_screen_passed"])

    def test_reject_inputs_and_preserve_sources(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "trial.npz"
            with np.load(p.EXAMPLE[1], allow_pickle=False) as src:
                data = dict(src)
            for extra in (dict(record_type="B"), dict(interrupted=True), dict(executable=False)):
                np.savez(file, **{**data, **extra})
                with self.assertRaises(ValueError):
                    p.identify(p.EXAMPLE[0], file)
            np.savez(file, **data)
            ident = p.identify(p.EXAMPLE[0], file)
            self.assertFalse(ident["user_confirmed_pair"])
            with self.assertRaisesRegex(ValueError, "确认"):
                p.inspect_pair(ident)
            self.assertEqual(p.inspect_pair(ident, confirmed=True)["grasp"]["record_type"], "ordinary")
            np.savez(file, **{**data, "fixture_id": "modified"})
            with self.assertRaisesRegex(ValueError, "变化"):
                p.inspect_pair(ident, confirmed=True)

    def test_export(self):
        with TemporaryDirectory() as tmp:
            path = p.export(self.output, tmp)
            report = json.loads((path / "report.json").read_text(encoding="utf-8"))
            self.assertFalse(report["executable"])
            with np.load(path / "offline_plan.npz", allow_pickle=False) as arr:
                self.assertNotIn("ur_q", arr)
                self.assertNotIn("timestamp", arr)
                self.assertFalse(arr["executable"])
            with (path / "trajectory.csv").open(encoding="utf-8-sig") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 751)
            self.assertEqual(self.i, p.identify(*p.EXAMPLE))


if __name__ == "__main__":
    unittest.main()
