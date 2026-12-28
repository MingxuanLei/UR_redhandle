"""V2.3 双向离线测试，仅使用本地文件、模拟设备和模拟时钟。"""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import handle_fused_replay as replay
import handle_fusion as fusion
import handle_plan as plan
import handle_task as binding
import handle_trial as trial
from test_handle_fusion import Fake
from test_handle_trial import Simulator


class ReverseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not all(x.exists() for x in (*plan.EXAMPLE, plan.B_TEACH)):
            raise unittest.SkipTest("缺少 12/25 本地示教")
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name).resolve()
        base = patch.object(fusion, "BASE", cls.root)
        base.start()
        cls.addClassCleanup(base.stop)
        cls.identity = plan.identify(plan.EXAMPLE[0], plan.B_TEACH, "B_to_A")
        pair = plan.inspect_pair(cls.identity, confirmed=True)
        cls.result = plan.generate(pair)
        cls.folder = plan.export(cls.result, cls.root / "handle_plans")
        cls.task = fusion.generate(cls.folder / "offline_plan.npz")

    def test_state(self):
        for path, direction in [(plan.EXAMPLE[1], "B_to_A"), (plan.B_TEACH, "A_to_B")]:
            with self.assertRaises(ValueError):
                plan.identify(plan.EXAMPLE[0], path, direction)
        with self.assertRaises(ValueError):
            plan.inspect_pair(self.identity)
        with self.assertRaises(ValueError):
            binding.check_grasp_state({"grasp_state": "A"}, "other", "B")

    def test_unnumbered_sources(self):
        """V2.6 allows separate days of recording. Direction and source checks still apply."""
        model, teach = plan.EXAMPLE
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            doc = json.loads(model.read_text(encoding="utf-8-sig"))
            doc.pop("fixture_id", None)
            model_copy = root / "models.json"
            model_copy.write_text(json.dumps(doc), encoding="utf-8")
            teach_copy = root / "A.npz"
            with np.load(teach, allow_pickle=False) as src:
                data = dict(src)
            data.pop("fixture_id", None)
            data["grasp_state"] = "A"
            np.savez(teach_copy, **data)
            paths = dict(model=model_copy, A=teach_copy, B=plan.B_TEACH)
            review = binding.review(paths)
            self.assertEqual(review["fixture_id"], "")
            with patch.object(binding, "TASKS", root):
                saved = binding.write_task(review)
                self.assertEqual(binding.open_task(saved)[3], review)
            pair = plan.identify(model_copy, teach_copy)
            with self.assertRaisesRegex(ValueError, "确认"):
                plan.inspect_pair(pair)
            self.assertEqual(plan.inspect_pair(pair, confirmed=True)["grasp"]["state"], "A")
            with self.assertRaises(ValueError):
                plan.identify(model_copy, teach_copy, "B_to_A")

    def test_binding(self):
        paths = dict(model=plan.EXAMPLE[0], A=plan.EXAMPLE[1], B=plan.B_TEACH)
        data = binding.review(paths, "sim", {}, review_sources=True)
        with patch.object(binding, "TASKS", self.root):
            file = binding.write_task(data)
            for direction in binding.DIRECTIONS:
                model, teach, end = plan.from_task(file, direction)
                self.assertEqual(Path(teach), paths[direction[0]])

    def test_axis_and_start(self):
        t = self.task
        forward = trial.load_candidate(fusion.DEFAULT)
        model = lambda p: p.report["axis"]["models"]["joint_proximal"]
        np.testing.assert_allclose(model(t.rotation)["axis"], -np.array(model(forward)["axis"]))
        np.testing.assert_allclose(t.rotation.arrays["q_rad"][0], self.result["inputs"]["qa"])
        np.testing.assert_allclose(t.rotation.arrays["fk_base_tcp_m"],
                                   t.rotation.arrays["target_base_tcp_m"], atol=1e-8)
        self.assertEqual(t.info["stages"], ["approach_and_grasp","hold_B","rotate_B_to_A"])
        self.assertIn("tcp_A_mm", model(t.rotation))

    def test_speed(self):
        for pct in (5, 10, 50, 100):
            d, info = fusion.playback_data(self.task, pct)
            self.assertAlmostEqual(info["grasp_s"], 18.08)
            self.assertAlmostEqual(info["rotation_s"], 600 / pct)
            np.testing.assert_allclose(d["q_rad"][[info["grasp_index"],-1]],
                                       self.task.rotation.arrays["q_rad"][[0,-1]])

    def test_reverse_replay(self):
        sim = Fake(self.task, 100)
        with patch.object(replay, "time", SimpleNamespace(monotonic=lambda:sim.t)):
            self.assertTrue(replay.run_fused(sim,self.task,True,self.root,sim,lambda msg:None,100))
        self.assertEqual((sim.calls,sim.stops), (len(sim.q),2))
        folder = next(self.root.glob("fused_*"))
        meta = json.loads((folder / "trial.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["direction"], "B_to_A")
        self.assertEqual(meta["phases"]["1"], "B_check")
        with np.load(folder / "trial.npz") as d:
            self.assertEqual(d["wrench"].shape[1],6)
            self.assertEqual(set(d["phase"]),{-1,0,1,2,3})

    def test_rotation_only(self):
        p = self.task.rotation
        s = Simulator(p)
        s.q, _, s.tcp = trial.rotation_path(p,100,p.arrays["q_rad"][0])
        opts = dict(mode="contact", fraction=1., confirmed=True, rotation_percent=100, log_wrench=False)
        with patch.object(trial, "time", SimpleNamespace(monotonic=lambda:s.t)):
            msg = trial.run_trial(s,p,opts,s,lambda x:None,self.root)
        self.assertIn("跟踪完成",msg)
        self.assertEqual(s.calls,len(s.q))

    def test_wrong_report(self):
        other = self.root / "wrong"
        other.mkdir()
        report = dict(self.result["report"],direction="A_to_B")
        (other/"report.json").write_text(json.dumps(report),encoding="utf-8")
        file = other/"offline_plan.npz"
        file.write_bytes((self.folder/file.name).read_bytes())
        with self.assertRaisesRegex(ValueError,"方向"):
            trial.load_candidate(file)
