"""V2.2 回归测试。只使用内存设备和模拟时钟。"""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from tests.test_handle_trial import Simulator
from handle_fusion import BASE,load_task,playback_data
import handle_fused_replay as replay


class Fake(Simulator):
    def __init__(self,task,percent=10):
        super().__init__(task.rotation)
        self.moves=0
        self.joint_offset=.2
        self.opening=1.
        data,self.timing=playback_data(task,percent)
        self.q,self.tcp=[np.concatenate((data[key][:self.timing["grasp_index"]+1],
                                        data[key][self.timing["rotation_start"]:]))
                         for key in ("q_rad","tcp_m_rad")]

    @property
    def last_feedback_time(self): return self.t
    def getAsyncOperationProgress(self): return -1
    def move_j_async(self,q):
        np.testing.assert_array_equal(q,self.q[0])
        self.joint_offset=0.
        self.moves+=1
        return True
    def command_opening(self,value):
        self.opening=value
        return True
    def stopJ(self): self.stops+=1


class FusedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task=load_task(next((BASE/"handle_tasks").glob("grasp_A_to_B_20261225_211056_562992/full_task.npz")))

    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.s=Fake(self.task)

    def execute(self,log=False,confirmed=None):
        with patch.object(replay,"time",SimpleNamespace(monotonic=lambda:self.s.t)):
            return replay.run_fused(self.s,self.task,log,self.root,self.s,lambda msg:None,
                                    self.s.timing["rotation_percent"],confirmed_empty_opening=confirmed)

    def test_zero_before_replay(self):
        with patch("handle_ft_zero.zero_before_recording", side_effect=RuntimeError("zero failed")) as z:
            with self.assertRaisesRegex(RuntimeError, "zero failed"):
                replay.run_fused(self.s,self.task,True,self.root,self.s,lambda msg:None,zero_ft=True)
            z.assert_called_once()
            self.assertEqual(self.s.moves,0)

    def test_speed(self):
        first,info=playback_data(self.task,5)
        n=info["A_index"]+1
        self.assertAlmostEqual(info["grasp_s"],14.38,delta=.008)
        for percent in (10,25,37,50,75,100):
            data,d=playback_data(self.task,percent)
            self.assertAlmostEqual(d["rotation_s"],600/percent,delta=.008)
            for key in ("q_rad","opening_reference","tcp_m_rad"):
                np.testing.assert_array_equal(data[key][:n],first[key][:n])
            np.testing.assert_allclose(data["q_rad"][[0,n-1,-1]],
                self.task.data["q_rad"][[0,self.task.info["A_index"],-1]])
        np.testing.assert_allclose(data["q_rad"][d["rotation_start"]:],self.task.rotation.arrays["q_rad"])
        self.s=Fake(self.task,100)
        self.assertTrue(self.execute())
        for invalid in (0,101):
            with self.assertRaises(ValueError):
                playback_data(self.task,invalid)

    def test_feedback_lag_and_deviation(self):
        messages=[]
        q,tcp=self.s.q,self.s.tcp
        self.assertIsNone(replay.check_tracking(q,tcp,384,0,q[368],tcp[368],1,None,messages.append))
        self.assertEqual(messages,[])
        def check(offset,stamp,since):
            return replay.check_tracking(q,tcp,384,0,q[368]+[offset,0,0,0,0,0],
                                         tcp[368],stamp,since,messages.append)
        first=check(.03,1,None)
        self.assertIn("J1",messages[0][1])
        self.assertIsNone(check(0,1.02,first))
        with self.assertRaisesRegex(ValueError,"持续失跟"):
            check(.03,1.14,first)
        with self.assertRaisesRegex(ValueError,"路径偏离"):
            check(.1,1,None)

    def test_local_range_and_motion_goals(self):
        calls = []
        self.s.isJointsWithinSafetyLimits=lambda pt: calls.append(pt) or True
        self.assertTrue(self.execute())
        np.testing.assert_array_equal(calls, self.s.q[[0,self.s.timing["grasp_index"],-1]])
        for value in (np.nan, np.inf, 2*np.pi+.01):
            q = self.s.q.copy()
            q[388,3] = value
            with self.assertRaisesRegex(ValueError,"关节路径"):
                replay.validate_joint_path(q)

    def test_reject_bad_goal(self):
        self.s.isJointsWithinSafetyLimits=lambda pt:False
        with self.assertRaisesRegex(ValueError,"限位"):
            self.execute()
        self.assertEqual(self.s.moves,0)

    def test_all(self):
        self.assertTrue(self.execute(True))
        self.assertEqual((self.s.moves,self.s.calls,self.s.stops),(1,len(self.s.q),2))
        with np.load(next(self.root.glob("*/trial.npz"))) as log:
            self.assertEqual(set(log["phase"]),{-1,0,1,2,3})
            self.assertTrue(np.all(np.diff(log["robot_s"])>0))
            self.assertEqual(log["wrench"].shape[1],6)

    def test_no_record(self):
        self.assertTrue(self.execute())
        self.assertFalse(list(self.root.iterdir()))

    def test_closing_lag_does_not_block_commands(self):
        s=self.s
        data,info=playback_data(self.task,10)
        targets=data["opening_reference"][:info["A_index"]+1]
        interval=max(1,round(replay.GRIPPER_TARGET_PERIOD_S/replay.DT))
        k=int(np.argmin(abs(targets[::interval]-.805)))*interval
        sent={}
        command=s.command_opening
        def issue(value):
            sent[s.calls]=value
            return command(value)
        s.command_opening=issue
        s.get_actual_opening=lambda: .936 if k-interval<=s.calls<=k+interval else s.opening
        self.assertGreater(.936-targets[k],.10)
        self.assertTrue(self.execute())
        self.assertAlmostEqual(sent[k],targets[k])
        self.assertAlmostEqual(sent[info["A_index"]],targets[-1])

    def test_gripper_catches_up_at_a(self):
        s=self.s
        lag=[.936]*15
        s.get_actual_opening=lambda: lag.pop() if s.stops==1 and lag else s.opening
        self.assertTrue(self.execute())
        self.assertFalse(lag)

    def test_invalid_gripper_feedback_while_closing(self):
        self.s.feedback_is_fresh=lambda: self.s.calls<900
        with self.assertRaisesRegex(ValueError,"夹爪反馈无效"):
            self.execute()
        self.assertEqual(self.s.calls,900)

    def test_grasp_lost(self):
        self.s.get_actual_opening=lambda: self.s.opening if self.s.stops==0 else 1.
        with self.assertRaisesRegex(ValueError,"夹爪开度"):
            self.execute()
        self.assertEqual(self.s.calls,self.s.timing["A_index"]+1)

    def test_stop_entry(self):
        self.s.move_j_async=lambda q:setattr(self.s,"cancelled",True) or True
        self.assertFalse(self.execute())
        self.assertEqual((self.s.stops,self.s.calls),(1,0))

    def test_cancel_grasp(self):
        self.s.waitPeriod=lambda t:setattr(self.s,"cancelled",True)
        self.assertFalse(self.execute())
        self.assertEqual((self.s.stops,self.s.calls),(1,1))

    def test_closed(self):
        self.s.opening=.18
        with self.assertRaisesRegex(ValueError,"张开"):
            self.execute()
        self.assertEqual(self.s.moves,0)

    def test_confirmed_empty_gripper_precedes_move(self):
        for d in ("A_to_B","B_to_A"):
            self.task = load_task(next((BASE/"handle_tasks").glob(f"grasp_{d}_*/full_task.npz")))
            s = self.s = Fake(self.task,100)
            s.opening = .82
            target = self.task.data["opening_reference"][0]
            sent, moving = s.command_opening, s.move_j_async
            issued = []
            def command(value):
                if not s.moves:
                    self.assertEqual(s.calls,0)
                    issued.append(value)
                return sent(value)
            def move(q):
                self.assertEqual(issued,[target])
                self.assertAlmostEqual(s.opening,target)
                self.assertGreaterEqual(s.t,.1)
                return moving(q)
            s.command_opening, s.move_j_async = command, move
            self.assertTrue(self.execute(True,confirmed=.82))
            self.assertEqual(s.moves,1)
        for path in self.root.glob("*/trial.npz"):
            with np.load(path) as log:
                self.assertIn(-2,log["phase"])

    def test_open_timeout_or_stale(self):
        for stale in (False, True):
            s = self.s = Fake(self.task)
            s.opening = .72
            s.command_opening=lambda x:True
            s.feedback_is_fresh=lambda:not stale or s.t<.05
            with self.assertRaisesRegex(ValueError,"反馈无效" if stale else "张开超时"):
                self.execute(confirmed=.72)
            self.assertEqual((s.calls,s.moves),(0,0))

    def test_no_open_under_changed_conditions(self):
        for change in ("limit","running","drift","stale","safety"):
            s = self.s = Fake(self.task)
            s.opening = .7
            s.command_opening=lambda value:self.fail("unexpected gripper motion")
            if change=="limit": s.isJointsWithinSafetyLimits=lambda q:False
            if change=="running": s.getAsyncOperationProgress=lambda:1
            if change=="drift": s.opening=.4
            if change=="stale": s.feedback_is_fresh=lambda:False
            if change=="safety": s.isProtectiveStopped=lambda:True
            with self.assertRaises(ValueError):
                self.execute(confirmed=.7)
            self.assertEqual((s.calls,s.moves),(0,0))

    def test_cancel_during_open(self):
        s = self.s
        s.opening = .65
        s.command_opening=lambda target:setattr(s, "cancelled", True) or True
        self.assertFalse(self.execute(confirmed=.65))
        self.assertEqual((s.calls,s.moves),(0,0))

    def test_tamper(self):
        with np.load(self.task.path) as d:
            payload=dict(d)
        payload["q_rad"][200,1]+=.001
        np.savez(self.root/"bad.npz",**payload)
        with self.assertRaisesRegex(ValueError,"任务内容不符"):
            load_task(self.root/"bad.npz")


if __name__=="__main__":
    unittest.main()
