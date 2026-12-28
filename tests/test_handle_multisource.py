"""Offline V2.7.3 regression. No real receiver, no robot connections."""
import csv
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import handle_force_analysis as analysis
import handle_force_charts as charts
import handle_fused_replay as replay
import handle_multisource as multi
from handle_static_panel import acquire
from tests.test_handle_fusion import Fake, load_task, BASE
from tests.test_handle_static import Receiver


class Sensors(Receiver):
    def __init__(self, moving=False):
        super().__init__(move=moving)
        self.t0 = time.monotonic()

    def getTimestamp(self):
        return int((time.monotonic()-self.t0)*50)/50

    def getFtRawWrench(self): return list(range(6))
    def getTargetMoment(self): return [-2.]*6
    def getActualCurrent(self): return [.5]*6
    def getPayloadInertia(self): return [.1,.2,.3,0,0,0]


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_cross_frame_and_unsupported(self):
        rx = Sensors()
        rx.getTimestamp = lambda: 100
        rx.getActualCurrent = lambda: [np.inf]*6
        self.assertTrue(np.isnan(list(multi.supplement(rx, 99).values())).all())
        s = multi.supplement(rx, 100)
        self.assertTrue(np.isnan(s["joint_current"]).all())
        self.assertEqual(s["joint_target_moment"], [-2.]*6)
        self.assertIsNone(multi.optional(None,"getTCPOffset"))

    def test_no_control_query_while_replaying(self):
        path = next((BASE/"handle_tasks").glob("grasp_A_to_B_*/full_task.npz"), None)
        if not path:
            self.skipTest("No local task")
        task = load_task(path)
        sim = Fake(task,100)
        sim.getJointTorques = Mock(return_value=[12.]*6)
        sim.getTCPOffset = Mock(return_value=[0.,0.,.14,0.,0.,0.])
        sim.getTargetMoment = lambda: [4.]*6
        sim.getActualCurrent = lambda: [1.]*6
        sim.getFtRawWrench = lambda: [2.]*6
        with patch.object(replay, "time", SimpleNamespace(monotonic=lambda:sim.t)):
            self.assertTrue(replay.run_fused(sim,task,True,self.root,sim,lambda msg:None,100))
        sim.getJointTorques.assert_not_called()
        sim.getTCPOffset.assert_called_once()
        run = analysis.analyze(next(self.root.iterdir()))
        self.assertNotIn("joint_torque_1",run.data)
        self.assertTrue(np.all(run.data["joint_target_moment_1"]==4))
        self.assertEqual(run.report["multi"]["tcp_offset_m_rad"][2],.14)

    def static(self, moving):
        rx = Sensors(moving)
        ctl = SimpleNamespace(getJointTorques=Mock(return_value=[.123]*6),
                              getTCPOffset=lambda: [0,0,.12,0,0,0])
        c = SimpleNamespace(demo=False,active=False,saving=False,halt=threading.Event(),
            dashboard=SimpleNamespace(fresh=lambda:None),ready=lambda s:True,
            ur=SimpleNamespace(connected=True,ip="fake",rtde_r=rx,rtde_c=ctl),
            gripper=SimpleNamespace(feedback_is_fresh=lambda:False))
        cfg = dict(name="S01", requested_s=1, receiver="existing",ip="fake")
        self.assertTrue(acquire(c,cfg,self.root,threading.Event(),lambda *args:None))
        return ctl,analysis.analyze(next(self.root.iterdir()))

    def test_moving_skip(self):
        ctl,r = self.static(True)
        ctl.getJointTorques.assert_not_called()
        self.assertEqual(r.report["multi"]["valid"]["joint_torque"],0)

    def test_static_and_exports(self):
        ctl,r = self.static(False)
        m = r.report["multi"]
        self.assertEqual(m["payload"]["inertia_kg_m2"][2],.3)
        self.assertEqual(m["payload"]["mass_kg"],1.2)
        self.assertGreater(m["valid"]["joint_torque"],0)
        self.assertLess(m["valid"]["joint_torque"],r.report["samples"])
        self.assertLessEqual(np.nanmax(abs(r.data["torque_delta_ms"])),11)
        self.assertAlmostEqual(np.nanmean(r.data["joint_torque_3"]),.123)
        self.assertEqual(ctl.getJointTorques.call_count,m["torque_query"]["attempts"])
        self.assertTrue(np.allclose(np.nanmean(r.data["joint_current_4"]),.5))
        self.assertIn("joints", charts.views(r,[r]))
        sub = next(p for p in analysis.export([r],self.root).iterdir() if p.is_dir())
        for key in ("joints", "force_sources", "flange", "spikes"):
            self.assertTrue((sub/(key+".png")).is_file())
        with (sub/"spikes.csv").open(encoding="utf-8-sig") as f:
            self.assertEqual(len(list(csv.DictReader(f))),0)
        self.assertEqual(json.loads((sub/"analysis.json").read_text(encoding="utf8"))["multi"]["valid"],m["valid"])

    def test_timing_rejections(self):
        meta = {}
        sampler = multi.StaticTorque(None,None,meta,0,None,None,None)
        sampler.samples = [(1.,.02,2.,[1.]*6), (1.001,.021,2.,[2.]*6),
                           (1.05,.05,2.,[3.]*6), (1.1,.1,2.,[4.]*6)]
        sampler.info["attempts"] = 4
        rows = [dict(robot_s=1.,qd_rad_s=[0.]*6),dict(robot_s=1.1,qd_rad_s=[.2]*6)]
        sampler.close(rows)
        self.assertEqual(meta["torque_query"]["matched"],1)
        self.assertEqual(rows[0]["joint_torque"],[1.]*6)
        self.assertTrue(np.isnan(rows[1]["joint_torque"]).all())

    def test_new_gui_views(self):
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from GUI_redhandle import Workstation, parse_args
        app = QApplication.instance() or QApplication([])
        args = parse_args(["--demo"])
        args.offline = True
        w = Workstation(args)
        self.addCleanup(w.close)
        w.main_tabs.setCurrentIndex(5)
        f = w.force
        _, r = self.static(False)
        f.runs = [r]
        f.group.addItem("S01")
        self.assertIn("1.2 kg",f.info.toolTip())
        for name,axes in (("flange",2),("force_sources",2),("joints",3),("spikes",4)):
            index = f.view.findData(name)
            self.assertGreaterEqual(index,0)
            f.view.setCurrentIndex(index)
            app.processEvents()
            self.assertEqual(len(f.canvas.figure.axes),axes)
        self.assertIn("补偿力矩",f.hint.text())

    def test_events(self):
        t = np.arange(40)*.02
        t[10:] += .2
        w = np.zeros((40,6))
        w[[0,5,10,15,20,21,30],0]=12.
        p = np.zeros(40)
        p[15:] = 1
        np.savez(self.root/"trial.npz",robot_s=t,wrench=w,phase=p,wrench_raw=w*2,
                 joint_current=w*.1,joint_target_moment=w*.2)
        r = analysis.analyze(self.root)
        m = r.report["multi"]
        self.assertEqual((m["isolated"], m["uncertain"]),(2,3))
        self.assertEqual(m["events"][1]["flange_jump_N"],24)
        self.assertAlmostEqual(m["events"][1]["current_jump_A"],1.2)
        self.assertIsNone(m["events"][2]["TCP_jump_N"])
        self.assertAlmostEqual(m["median_interval_s"],.7)
        self.assertNotIn("joint_torque_1", r.data)
        json.dumps(r.report,allow_nan=False)
