"""Offline only. No network, CAN, camera, or physical controller objects."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import tempfile
import unittest
import json

import numpy as np

import handle_retreat as retreat
import handle_fused_replay as replay
from handle_autonomous import (RETREATS, auto_playback, auto_duration, generate_auto,
                               load_auto, make_tail, playback_data)
from tests.test_handle_retreat import Pair
from tests.test_handle_trial import Simulator


class Sim(Pair):
    def __init__(self, task, percent, speed, fault):
        super().__init__(task.original)
        self.data,self.spec = auto_playback(task,percent,speed)
        mask = np.isin(self.data["phase"],[0,2,5])
        self.q = self.data["q_rad"][mask]
        self.tcp = self.data["tcp_m_rad"][mask]
        self.rotation_commands = int(np.sum(mask & (self.data["phase"]!=5)))
        self.releases = []
        self.fault = fault
        self.sent_time = None
        self.messages = []

    def command_opening(self,value):
        if self.calls == self.rotation_commands:
            self.releases.append(value)
            if self.fault == "stop":
                self.cancelled = True
            if self.fault == "stuck":
                return True
            self.sent_time = self.t
        return super().command_opening(value)

    @property
    def last_feedback_time(self):
        return 0. if self.fault=="stale" else self.t

    def getActualTCPPose(self):
        pose = super().getActualTCPPose().copy()
        if self.fault == "drift" and self.releases:
            pose[0] += .008
        return pose

    def get_actual_opening(self):
        if self.fault=="close" and self.calls>self.rotation_commands:
            return .6
        return super().get_actual_opening()

    def servo_j(self,q,dt):
        if self.calls >= self.rotation_commands:
            assert self.opening>=.98 and self.sent_time is not None and self.t-self.sent_time>=.15
        if self.session is None:
            return Simulator.servo_j(self,q,dt)
        return super().servo_j(q,dt)

    def send(self,msg):
        if msg[0]!="sample":
            self.messages.append(msg)
        assert self.session is None or self.session.stage not in ("waiting","manual","handover")

    def waitPeriod(self,tick):
        self.t += .008


class AutonomousTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.tasks={}
        for direction,stamp in [("A_to_B","224908_216360"),("B_to_A","225023_345505")]:
            file=RETREATS/f"retreat_{direction}_20261226_{stamp}.npz"
            if not file.exists():
                raise unittest.SkipTest("Local teaching sources unavailable")
            cls.tasks[direction]=generate_auto(file,Path(cls.tmp.name))

    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out=Path(tmp.name)

    def execute(self,d="B_to_A",follow=False,log=False,percent=100,speed=100,fault=""):
        task=self.tasks[d]
        sim=self.sim=Sim(task,percent,speed,fault)
        sim.session=retreat.FollowSession(sim,sim,sim.send,(1.5,3.,.15),self.out) if follow else None
        clock=SimpleNamespace(monotonic=lambda:sim.t)
        with patch.object(replay,"time",clock),patch.object(retreat,"time",clock):
            return replay.run_fused(sim,task,log,self.out,sim,sim.send,percent,sim.session,
                                    retreat_percent=speed)

    def test_both_directions(self):
        for d in self.tasks:
            for pv in (False, True):
                with self.subTest(direction=d,pv=pv):
                    self.assertTrue(self.execute(d,follow=pv,log=pv,speed=50 if pv else 100))
                    s=self.sim
                    self.assertEqual(s.calls,len(s.q))
                    self.assertFalse(s.manual or s.active or s.master.follow)
                    with np.load(self.tasks[d].retreat) as f:
                        a=f["gripper_target_open"]
                        np.testing.assert_array_equal(s.releases,a[np.diff(a,prepend=a[0])!=0])
                    if pv:
                        self.assertTrue(s.master.held)
                        np.testing.assert_allclose(s.master.targets[-1],s.q[-1],atol=1e-9)
                        folder=next(Path(value) for k,value in s.messages if k=="folder")
                        with np.load(folder/"trial.npz") as trial:
                            self.assertTrue({0,1,2,3,4,5}<=set(trial["phase"]))
                            self.assertEqual(trial["wrench"].shape[1],6)
                        self.assertIn("完成",json.loads((folder/"trial.json").read_text(encoding="utf8"))["result"])
                    else:
                        self.assertFalse(any(k=="folder" for k,v in s.messages))

    def test_offset_removed_and_speed_independent(self):
        for d,task in self.tasks.items():
            if d=="B_to_A":
                self.assertGreater(task.info["validation"]["pre_open_peak_mm"],8.)
            for rot,speed in [(100,100),(10,25),(67,81)]:
                data,x=auto_playback(task,rot,speed)
                i,j=x["rotation_end"],x["retreat_start"]
                self.assertAlmostEqual(x["duration_s"],auto_duration(task,rot,speed))
                self.assertTrue(np.all(data["q_rad"][i:j+1]==data["q_rad"][i]))
                self.assertTrue(np.allclose(data["tcp_m_rad"][i:j+1,:3],data["tcp_m_rad"][i,:3]))
                self.assertTrue(np.min(data["opening_reference"][j:])>=.99)
                with np.load(task.retreat) as f:
                    np.testing.assert_allclose(data["q_rad"][-1],f["ur_q"][-1],atol=1e-9)

    def test_no_retreat_on_release_failure(self):
        for fault in ("stuck","stale","stop"):
            with self.subTest(fault=fault):
                if fault=="stop":
                    self.assertFalse(self.execute(fault=fault,follow=True))
                else:
                    with self.assertRaisesRegex(ValueError,"开度反馈"):
                        self.execute(fault=fault)
                self.assertEqual(self.sim.calls,self.sim.rotation_commands)
                self.assertFalse(self.sim.active or self.sim.manual)

    def test_hold_drift_during_release(self):
        with self.assertRaisesRegex(ValueError,"偏移|偏差"):
            self.execute(fault="drift")
        self.assertEqual(self.sim.calls,self.sim.rotation_commands)

    def test_default_speeds_and_independent_options(self):
        for d, pv in (("A_to_B", True), ("B_to_A", False)):
            self.assertTrue(self.execute(d,follow=pv,log=not pv,percent=10,speed=25))
            self.assertEqual(self.sim.calls,len(self.sim.q))
            self.assertEqual(any(k=="folder" for k,v in self.sim.messages),not pv)

    def test_stop_if_recloses(self):
        with self.assertRaisesRegex(ValueError,"撤离时夹爪"):
            self.execute(fault="close",follow=True)
        self.assertEqual(self.sim.calls,self.sim.rotation_commands+1)
        self.assertTrue(self.sim.master.held)

    def test_reject_mismatch_and_edit(self):
        task=self.tasks["A_to_B"]
        with self.assertRaisesRegex(ValueError,"来源"):
            make_tail(self.tasks["B_to_A"].retreat,task.original,playback_data(task.original,100)[0])
        with np.load(task.path) as z:
            values=dict(z)
        values["q_rad"][-1,0]+=.1
        edited=self.out/"bad.npz"
        np.savez(edited,**values)
        with self.assertRaisesRegex(ValueError,"内容不符"):
            load_auto(edited)


if __name__=="__main__":
    unittest.main()
