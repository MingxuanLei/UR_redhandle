"""Only simulated receivers and grippers. No controller or device initialization."""
import os
import threading
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication, QMessageBox
from GUI_redhandle import Workstation, parse_args
from handle_static_panel import adjust_opening

ZERO = (0.,)*6


class GripTests(unittest.TestCase):
    def setUp(self):
        self.now = 10.
        self.q = self.qd = ZERO
        self.gap = .99
        self.grip = NS(gripper=object(), last_feedback_time=self.now,
                       feedback_is_fresh=lambda: True, get_actual_opening=lambda:self.gap,
                       command_opening=Mock(return_value=True))
        receiver = NS(isConnected=lambda:True, getRobotMode=lambda:7, getSafetyMode=lambda:1)
        self.c = NS(gripper=self.grip, ur=NS(connected=True, rtde_r=receiver),
                    demo=False, active=False, saving=False, halt=threading.Event(),
                    ready=lambda s:True, dashboard=NS(fresh=lambda:True), log=Mock(),
                    check_motion=Mock())
        self.clock = NS(monotonic=lambda:self.now, sleep=self.tick)
        for stub in (patch("handle_static_panel.time", self.clock),
                     patch("handle_static_panel.feedback", lambda r: (self.now,self.q,self.qd,ZERO,ZERO,ZERO))):
            stub.start()
            self.addCleanup(stub.stop)

    def tick(self, dt):
        self.now += dt
        self.grip.last_feedback_time = self.now

    def test_one_target_feedback(self):
        def tick(dt):
            self.tick(dt)
            if self.grip.command_opening.called:
                self.gap = .1852
        self.clock.sleep = tick
        self.assertTrue(adjust_opening(self.c,.185,.99))
        self.grip.command_opening.assert_called_once_with(.185)
        self.assertGreater(self.now,10.49)

    def test_interlocks(self):
        for target in (-.01,1.001,float("nan")):
            with self.assertRaises(ValueError):
                adjust_opening(self.c,target,.99)
        for obj, key, value in [(self.c,"active",True),(self.c,"saving",True),
                                (self.c,"demo",True),(self.c.ur,"connected",False),
                                (self.grip,"last_feedback_time",0.),(self,"gap",.3),
                                (self,"qd",(.006,)*6)]:
            with self.subTest(key=key), patch.object(obj,key,value), self.assertRaises(RuntimeError):
                adjust_opening(self.c,.185,.99)
        self.c.halt.set()
        with self.assertRaises(RuntimeError):
            adjust_opening(self.c,.185,.99)
        self.grip.command_opening.assert_not_called()

    def test_joint_shift(self):
        self.clock.sleep = lambda dt: (self.tick(dt), setattr(self,"q",(.002,)*6))
        with self.assertRaisesRegex(RuntimeError,"六轴"):
            adjust_opening(self.c,.185,.99)
        self.grip.command_opening.assert_not_called()

    def test_stop_before_send(self):
        def stop(dt):
            self.tick(dt)
            self.c.halt.set()
        self.clock.sleep = stop
        with self.assertRaises(RuntimeError):
            adjust_opening(self.c,.185,.99)
        self.grip.command_opening.assert_not_called()

    def test_timeout_no_retry(self):
        with self.assertRaisesRegex(RuntimeError,"未确认到位"):
            adjust_opening(self.c,.185,.99,timeout=.5)
        self.grip.command_opening.assert_called_once()

    def test_stale_feedback_after_send(self):
        def tick(dt):
            self.now += dt
            if not self.grip.command_opening.called:
                self.grip.last_feedback_time = self.now
        self.clock.sleep = tick
        with self.assertRaisesRegex(RuntimeError,"反馈中断"):
            adjust_opening(self.c,.185,.99)
        self.grip.command_opening.assert_called_once()


class PanelTests(unittest.TestCase):
    def test_offline_and_mock_gui(self):
        app = QApplication.instance() or QApplication([])
        w = Workstation(parse_args(["--demo"]))
        self.addCleanup(w.close)
        w.timer.stop()
        w.vision.timer.stop()
        c, s = w.coordinator, w.trial.static
        s.gap_edit.setText("0.185")
        self.assertFalse(s.gap_button.isEnabled())
        with patch.object(w,"locked",False), patch.object(c,"demo",False), \
             patch.object(c.ur,"connected",True), patch.object(c,"ready",return_value=True), \
             patch.object(c.gripper,"feedback_is_fresh",return_value=True), \
             patch.object(c.gripper,"get_actual_opening",return_value=.99), \
             patch.object(w,"run_async") as run, patch.object(QMessageBox,"question") as confirm:
            w.buttons()
            for i in range(9):
                s.preview(i*.15, ZERO, ZERO, ZERO)
            for value in ("","-0.1","1.01","1e-2","nan","0.12345"):
                s.gap_edit.setText(value)
                self.assertFalse(s.gap_button.isEnabled())
            for value in ("1","0","0.185"):
                s.gap_edit.setText(value)
                self.assertTrue(s.gap_button.isEnabled())
            with patch.object(c,"teleop_running",True):
                s.adjust()
                self.assertFalse(s.gap_button.isEnabled())
            confirm.return_value = QMessageBox.No
            s.adjust()
            run.assert_not_called()
            def changed(*args):
                c.teleop_running = True
                return QMessageBox.Yes
            with patch.object(c,"teleop_running",False):
                confirm.side_effect = changed
                s.adjust()
                run.assert_not_called()
            confirm.side_effect = None
            confirm.return_value = QMessageBox.Yes
            s.adjust()
            self.assertEqual(run.call_args.args[0],s.gap_job)
            with patch.object(w,"worker_running",True),patch.object(w,"job",s.gap_job):
                w.buttons()
                self.assertTrue(w.main_tabs.isTabEnabled(4))
                self.assertFalse(s.start.isEnabled())
                self.assertFalse(s.gap_button.isEnabled())
                self.assertFalse(w.trial.start.isEnabled())
