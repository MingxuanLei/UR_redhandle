"""只使用内存模拟器和临时目录，不构造设备对象。"""
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
import numpy as np

import handle_trial as t


class Simulator:
    demo = active = saving = cancelled = False
    session_ok = True
    fixture_id = "simulation"
    ip = "192.168.3.15"

    def __init__(self, plan):
        self.ur = self.rtde_r = self.rtde_c = self.dashboard = self.gripper = self.halt = self
        self.t = 0.
        self.calls = self.stops = 0
        self.q, _, self.tcp = t.command_path(plan, 1., .25, plan.arrays["q_rad"][0])
        self.opening = plan.arrays["opening_reference"][0]
        self.force = 0.
        self.freeze = False
        self.joint_offset = 0.

    def getActualQ(self): return self.q[self.calls-1 if self.calls else 0]+self.joint_offset
    def getActualTCPPose(self): return self.tcp[self.calls-1 if self.calls else 0]
    def getActualQd(self): return [0.]*6
    def getActualTCPSpeed(self): return [0.]*6
    def getActualTCPForce(self): return [self.force,0.,0.,0.,0.,0.]
    def getRuntimeState(self): return 2
    def getSafetyMode(self): return 1
    def isProtectiveStopped(self): return False
    def isEmergencyStopped(self): return False
    def getTimestamp(self): return 0 if self.freeze else int(self.t*50)/50
    def fresh(self): return True
    def isConnected(self): return True
    def ready(self, s): return True
    def check_motion(self): pass
    def feedback_is_fresh(self): return True
    def get_actual_opening(self): return self.opening
    def isJointsWithinSafetyLimits(self, q): return True
    def is_set(self): return self.cancelled
    def wait(self, dt): self.t += dt
    def initPeriod(self): return self.t
    def waitPeriod(self, tick): self.t += .008
    def servoStop(self): self.stops += 1; return True
    def request_stop(self): self.cancelled = True

    def servo_j(self, q, dt):
        if not np.allclose(q,self.q[self.calls]):
            raise AssertionError("目标与规划不符")
        self.calls += 1
        return True


class TrialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        f = next(t.ROOT.parent.glob("handle_plans/A_to_B_20261225_171927_210973/offline_plan.npz"),None)
        if not f:
            raise unittest.SkipTest("本地参考数据不存在")
        cls.plan = t.load_candidate(f)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.sim = Simulator(self.plan)
        self.opts = dict(mode="contact",limits=[10.,1.],confirmed=True,fraction=1.,rate=.25)

    def execute(self):
        with patch.object(t,"time",SimpleNamespace(monotonic=lambda:self.sim.t)):
            return t.run_trial(self.sim,self.plan,self.opts,self.sim,lambda x:None,self.tmp.name)

    def test_complete(self):
        self.assertIn("跟踪完成",self.execute())
        self.assertEqual(self.sim.calls,len(self.sim.q))
        self.assertEqual(self.sim.stops,1)
        with np.load(next(Path(self.tmp.name).glob("*/trial.npz"))) as f:
            self.assertTrue(np.all(np.diff(f["robot_s"])>0))
            self.assertEqual(f["wrench"].shape[1],6)

    def test_direct_no_log(self):
        self.opts.pop("limits")
        self.opts["log_wrench"] = False
        self.assertIn("跟踪完成", self.execute())
        self.assertEqual(self.sim.stops, 1)
        self.assertFalse(list(Path(self.tmp.name).iterdir()))

    def test_direct_with_log(self):
        self.opts.pop("limits")
        self.opts["log_wrench"] = True
        self.assertIn("跟踪完成", self.execute())
        with np.load(next(Path(self.tmp.name).glob("*/trial.npz"))) as f:
            self.assertEqual(f["wrench"].shape[1],6)

    def test_force(self):
        self.sim.getActualTCPForce=lambda:[20. if self.sim.calls>15 else 0.]*6
        with self.assertRaisesRegex(ValueError,"力停止"):
            self.execute()
        self.assertEqual(self.sim.stops,1)
        self.assertTrue(next(Path(self.tmp.name).glob("*/trial.csv")).is_file())

    def test_timestamp(self):
        self.sim.getTimestamp=lambda:min(self.sim.t,.8)
        with self.assertRaisesRegex(ValueError,"反馈中断"):
            self.execute()
        self.assertEqual(self.sim.stops,1)

    def test_invalid_start(self):
        self.sim.joint_offset=.1
        with self.assertRaisesRegex(ValueError,"起点"):
            self.execute()
        self.assertEqual(self.sim.calls,0)

    def test_stop(self):
        self.sim.waitPeriod=lambda tick:setattr(self.sim,"cancelled",True)
        self.assertIn("停止请求",self.execute())
        self.assertEqual((self.sim.calls,self.sim.stops),(1,1))

    def test_empty_limits(self):
        self.opts["limits"]=[]
        with self.assertRaisesRegex(ValueError,"阈值"):
            self.execute()
        self.assertEqual(self.sim.calls,0)

    def test_partial_clear(self):
        self.opts.update(mode="clear",fraction=.1)
        self.sim.q,angle,self.sim.tcp = t.command_path(self.plan,.1,.25,self.sim.q[0])
        self.sim.feedback_is_fresh = lambda: False
        self.assertIn("跟踪完成",self.execute())
        self.assertAlmostEqual(angle[-1],self.plan.arrays["theta_rad"][-1]*.1)

    def test_torque(self):
        self.sim.getActualTCPForce=lambda:[0.,0.,0.,0.,0.,2. if self.sim.calls>20 else 0.]
        with self.assertRaisesRegex(ValueError,"力矩停止"):
            self.execute()
        self.assertEqual(self.sim.stops,1)

    def test_gripper_loss(self):
        self.sim.feedback_is_fresh=lambda:self.sim.calls<20
        with self.assertRaisesRegex(ValueError,"夹爪"):
            self.execute()
        self.assertEqual(self.sim.stops,1)

    def test_reject_limit(self):
        self.sim.isJointsWithinSafetyLimits=lambda q:False
        with self.assertRaisesRegex(ValueError,"关节限位"):
            self.execute()
        self.assertEqual(self.sim.calls,0)

    def test_record_only(self):
        self.opts=dict(mode="record")
        self.sim.is_set=lambda:self.sim.t>.5
        self.assertEqual(self.execute(),"采集结束")
        self.assertEqual((self.sim.calls,self.sim.stops),(0,0))


if __name__ == "__main__":
    unittest.main()
