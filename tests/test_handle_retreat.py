"""No hardware. Synthetic motor feedback and fake UR clock for both V2.3 tasks."""
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import handle_retreat as retreat
import handle_fused_replay as replay
from handle_fusion import BASE, load_task
from tests.test_handle_fusion import Fake
from ur_pv import TeleopCoordinator, ControlMode


class Master:
    initialized = True
    mode = "PV"
    tool = 0.
    follow = False
    held = False
    ok = True
    freeze = False
    def __init__(self, sim):
        self.sim = sim
        self.q = np.zeros(6)
        self.targets = []

    def get_motor_snapshot(self):
        num = 1 if self.freeze else 1+int(self.sim.t*500)
        return [dict(enable=True, err="使能", mode=self.mode if k<6 else "MIT", recv=num)
                for k in range(7)]

    def get_dh_q(self): return self.q.tolist()
    def get_tool_position(self): return self.tool
    def _dh_to_motor_targets_for_mit(self,q): return q
    def set_pv_target_dh(self,q,vel):
        self.q = np.asarray(q)
        return True

    def enable_pv_replay_follow(self,q,tool,*params):
        self.velocity=params[0]
        self.follow=True
        self.tool=tool
        return True

    def update_pv_replay_target(self,q,tool):
        self.targets.append(q)
        self.q = np.asarray(q)
        self.tool = tool
        return self.ok

    def disable_pv_replay_follow(self): self.follow=False
    def hold_current_in_pv(self,velocity):
        self.mode="PV"
        self.held=True
        return True

    def switch_to_mit_gravity(self):
        self.disable_pv_replay_follow()
        self.mode="MIT"
        # Small real-world residual errors must not become new UR commands.
        self.q += .009
        self.tool += .025
        return True


class Pair(Fake):
    control_mode = ControlMode.IDLE
    teleop_running = replay_running = False
    ur_q_to_master_equivalent = staticmethod(TeleopCoordinator.ur_q_to_master_equivalent)
    joint_error = staticmethod(TeleopCoordinator.joint_error)
    _set_control_mode = TeleopCoordinator._set_control_mode
    _send_teleop_servo_j = TeleopCoordinator._send_teleop_servo_j

    def __init__(self,task):
        super().__init__(task,100)
        self.master=Master(self)
        self.control_lock=threading.RLock()
        self.teleop_stop_event=threading.Event()
        self.manual=[]
        self.action="take"

    @property
    def active(self):
        return self.control_mode is not ControlMode.IDLE

    def servo_j(self,q,dt):
        if self.control_mode is ControlMode.REPLAY:
            return super().servo_j(q,dt)
        assert self.control_mode is ControlMode.TELEOP and not self.master.follow
        self.manual.append(q)
        return True

    def waitPeriod(self,tick):
        super().waitPeriod(tick)
        if len(self.manual)==4:
            self.master.tool=1.
            self.master.q[0]+=.01
        if len(self.manual)==30:
            if self.action=="abort":
                self.cancelled=True
            else:
                self.session.finish.set()

    def send(self,msg):
        if self.session.stage=="waiting":
            if self.action=="hold":
                self.session.finish.set()
            elif self.action=="drift":
                self.master.tool+=.15
            else:
                self.session.take.set()


class FollowSpeedTests(unittest.TestCase):
    def test_motor_limits_at_start_and_update(self):
        motors = [SimpleNamespace(PV=SimpleNamespace()) for _ in range(6)]
        m = SimpleNamespace(initialized=True, can=SimpleNamespace(motors=motors),
                            command_lock=threading.RLock(), data_lock=threading.RLock(),
                            _dh_to_motor_targets_for_mit=lambda q:q,
                            _pack_command_for_mode=lambda motor,mode:None,
                            _switch_arm_mode=lambda mode:True, log=lambda msg:None)
        backend = retreat.pv.MasterArmController
        for speed, expected in ((1., 1.), (1.25, 1.25), (1.5, 1.5), (2., 1.5)):
            self.assertTrue(backend.enable_pv_replay_follow(m, [0.]*6, .5, speed, 3., .15))
            self.assertEqual([x.PV.velocity_lim for x in motors], [expected]*6)
            self.assertTrue(backend.update_pv_replay_target(m, [.01]*6, .6))
            self.assertEqual([x.PV.velocity_lim for x in motors], [expected]*6)
        self.assertFalse(backend.enable_pv_replay_follow(m, [0.]*6, .5, float("nan"), 3., .15))


class HandoverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = {}
        for d in ("A_to_B","B_to_A"):
            p=next(BASE.glob(f"handle_tasks/grasp_{d}_*/full_task.npz"),None)
            if not p:
                raise unittest.SkipTest("需要本地双向完整任务")
            cls.tasks[d]=load_task(p)

    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)

    def execute(self,d="A_to_B",action="take",logging=True,record=True,velocity=1.5):
        task=self.tasks[d]
        sim=self.s=Pair(task)
        sim.action=action
        sim.session=retreat.FollowSession(sim,sim,sim.send,(velocity,3.,.15),self.root)
        sim.session.record_trajectory=record
        if action in ("lag", "stuck", "off_path", "align"):
            def measured():
                i = len(sim.master.targets)
                q = sim.master.q.copy()
                if action == "align" and not i and sim.session.stage == "align":
                    q[0] += .045
                if action == "lag" and 20 <= i < 620:
                    q = np.array(sim.master.targets[i-20])
                    if i == 388:
                        sim.gap388 = abs(q[3] - sim.q[i,3])
                if action == "stuck" and i >= 310:
                    q = np.array(sim.master.targets[309])
                if action == "off_path" and 350 <= i < 540:
                    q[2:4] += (.152, .244)
                return q.tolist()
            sim.master.get_dh_q = measured
        if action=="freeze": sim.master.freeze=True
        if action=="fail": sim.master.ok=False
        if action=="no_mit": sim.master.switch_to_mit_gravity=lambda:False
        if action=="uninitialized": sim.master.initialized=False
        clock=SimpleNamespace(monotonic=lambda:sim.t)
        with patch.object(replay,"time",clock),patch.object(retreat,"time",clock):
            return replay.run_fused(sim,task,logging,self.root,sim,sim.send,100,sim.session)

    def test_master_alignment_and_delayed_pv(self):
        self.assertTrue(self.execute(action="align", logging=False))
        self.assertTrue(self.execute(action="lag", logging=False))
        self.assertAlmostEqual(self.s.gap388, .1723, places=3)
        self.assertEqual(len(self.s.master.targets),len(self.s.q))
        self.assertEqual(self.s.session.meta["pv_peak_joint"],4)

    def test_dynamic_gaps_are_diagnostic_only(self):
        for direction in self.tasks:
            with self.subTest(direction=direction):
                self.assertTrue(self.execute(direction, action="off_path", logging=False))
                self.assertEqual(self.s.master.velocity, 1.5)
                self.assertGreater(self.s.session.meta["pv_peak_gap_rad"], .20)
                np.testing.assert_allclose(self.s.master.targets, self.s.q, atol=1e-9)

    def test_stuck_at_grasp_cannot_enter_rotation(self):
        with self.assertRaisesRegex(ValueError, "主从或 M7 未对齐"):
            self.execute(action="stuck", logging=False)
        self.assertFalse(self.s.active or self.s.manual)
        self.assertEqual(self.s.calls, self.s.timing["grasp_index"]+1)
        self.assertTrue(self.s.master.held)

    def test_bad_follow_speed_before_motion(self):
        for speed in (1.51, float("nan")):
            with self.assertRaisesRegex(ValueError, "PV 跟随上限"):
                self.execute(logging=False, velocity=speed)
            self.assertEqual((self.s.moves, self.s.calls), (0, 0))

    def test_both(self):
        for d,log in (("A_to_B",True),("B_to_A",False)):
            with self.subTest(direction=d):
                self.assertTrue(self.execute(d,logging=log))
                s=self.s
                np.testing.assert_allclose(s.master.targets,s.q,atol=1e-9)
                self.assertEqual(s.stops,3)
                self.assertFalse(s.active or s.master.follow or s.teleop_running)
                self.assertTrue(s.master.held)
                np.testing.assert_allclose(s.manual[0],s.q[-1])
                self.assertAlmostEqual(s.manual[-1][0],s.q[-1][0]+.01)
                with np.load(s.session.saved) as f:
                    self.assertEqual(str(f["direction"]),d)
                    self.assertEqual(str(f["source_task_sha256"]),self.tasks[d].sha)
                    self.assertFalse(f["interrupted"])
                    self.assertFalse(f["executable"])
                    self.assertEqual("actual_tcp_force" in f,log)
                    self.assertAlmostEqual(f["gripper_open"][0],f["gripper_target_open"][0])
                    self.assertGreater(f["gripper_open"][-1],.95)
                    self.assertTrue(np.all(np.diff(f["timestamp"])>0))
        self.assertEqual(len(list(self.root.glob("fused_*/trial.npz"))),1)

    def test_take_without_trajectory(self):
        for d, logging in (("A_to_B",False),("B_to_A",True)):
            with self.subTest(direction=d):
                self.assertTrue(self.execute(d,logging=logging,record=False))
                s = self.s
                self.assertFalse(s.session.frames or s.session.saved or s.active)
                self.assertEqual(len(s.manual),30)
                self.assertAlmostEqual(s.manual[-1][0],s.q[-1][0]+.01)
                self.assertTrue(s.master.held)
                self.assertFalse(list(self.root.glob("retreat*.npz")))
                if not logging:
                    self.assertFalse(list(self.root.iterdir()))
                else:
                    with np.load(next(self.root.glob("fused_*/retreat_wrench.npz"))) as f:
                        self.assertEqual(f["actual_tcp_force"].shape,(30,6))
                        self.assertFalse(f["interrupted"])
                        self.assertFalse({"ur_q","actual_tcp_pose","master_q","gripper_open"} & set(f.files))
                        self.assertTrue(np.all(np.diff(f["timestamp"])>0))

    def test_abort_without_trajectory(self):
        for logging in (False,True):
            self.assertFalse(self.execute(action="abort",logging=logging,record=False))
            self.assertFalse(self.s.active or self.s.session.saved)
            self.assertFalse(list(self.root.glob("retreat*.npz")))
            if logging:
                with np.load(next(self.root.glob("fused_*/retreat_wrench.npz"))) as f:
                    self.assertTrue(f["interrupted"])
            else:
                self.assertFalse(list(self.root.iterdir()))

    def test_hold_without_takeover(self):
        self.assertTrue(self.execute(action="hold"))
        self.assertFalse(self.s.manual or self.s.session.saved or self.s.active)
        self.assertTrue(self.s.master.held)

    def test_interrupted(self):
        self.assertFalse(self.execute(action="abort"))
        self.assertFalse(self.s.active)
        with np.load(self.s.session.saved) as f:
            self.assertTrue(f["interrupted"])

    def test_no_start(self):
        for action in ("freeze","uninitialized"):
            with self.assertRaises(ValueError):
                self.execute(action=action,logging=False)
            self.assertEqual(self.s.moves,0)
            self.assertFalse(self.s.active)

    def test_failure(self):
        for action in ("fail","drift","no_mit"):
            with self.subTest(action=action):
                with self.assertRaises(ValueError):
                    self.execute(action=action,logging=False)
                self.assertFalse(self.s.manual or self.s.master.follow or self.s.active)
                self.assertTrue(self.s.master.held)

    def test_tool(self):
        self.assertEqual(retreat.relative_opening(.23,.23,.18),.18)
        self.assertAlmostEqual(retreat.relative_opening(1,.23,.18),1)
        self.assertAlmostEqual(retreat.relative_opening(0,.23,.18),0)
