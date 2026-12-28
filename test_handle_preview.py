"""V2.7.2 离线测试，设备、相机线程和动作提交均使用模拟对象。"""
import os
import sys
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication, QMessageBox
from GUI_redhandle import Workstation, PVWorkstation, parse_args
from handle_motion_panel import Camera
import record_handle_motion as rec

ZERO = (0.,) * 6


def settle(gate, n=32):
    now = time.monotonic_ns()
    for i in reversed(range(n)):
        gate.observe(now - i * 20_000_000, ZERO, ZERO, ZERO)


class StationaryTests(unittest.TestCase):
    def test_window_and_latch(self):
        g = rec.StationaryGate()
        settle(g, 29)
        self.assertTrue(g.begin())
        settle(g)
        self.assertFalse(g.begin())
        g.observe(g.last + 1, ZERO, ZERO, (0.01,) + ZERO[1:])
        settle(g)
        self.assertIn("移动", g.end())
        self.assertTrue(g.reason())
        settle(g)
        self.assertFalse(g.begin())
        g.observe(g.last + 1, (0.0006,) + ZERO[1:], ZERO, ZERO)
        self.assertIn("漂移", g.end())

    def test_gap_speed_and_block(self):
        g = rec.StationaryGate()
        for speed in [(0.002,) + ZERO[1:], ZERO[:5] + (0.02,)]:
            settle(g)
            g.observe(g.last + 1, ZERO, speed, ZERO)
            self.assertTrue(g.begin())
        settle(g)
        with patch.object(time, "monotonic_ns", return_value=g.last + 200_000_000):
            self.assertTrue(g.begin())
        settle(g)
        g.inhibit("遥操作中")
        settle(g)
        g.inhibit("")
        self.assertTrue(g.begin())

    def test_camera_worker(self):
        for mode in ("denied", "interrupted", "complete"):
            with self.subTest(mode=mode):
                opts = SimpleNamespace(serial=None, fps=30, camera_only=False, tcp_pose=None, output=None)
                cam = Camera(opts, False)
                events = []
                cam.event.connect(lambda name, arg: events.append(name))
                cam.commands.put(("connect", None))
                cam.commands.put(("start", "A_to_B"))
                cam.commands.put(("stop", None))
                def frames(*args):
                    if events[-1:] == ["connected"]:
                        settle(cam.gate)
                        if mode == "denied":
                            cam.gate.inhibit("遥操作中")
                    if mode == "interrupted" and "recording" in events:
                        cam.gate.observe(cam.gate.last + 1, ZERO, (0.01,) + ZERO[1:], ZERO)
                    if events[-1:] in (["denied"], ["saved"], ["interrupted"]) or cam.commands.empty():
                        cam.quit_requested.set()
                    return object()
                rs = MagicMock()
                rs.context.return_value.query_devices.return_value = ["fake"]
                with patch.dict(sys.modules, pyrealsense2=rs), \
                     patch.object(rec, "get_frame", side_effect=frames), \
                     patch.object(rec, "camera_metadata", return_value={"serial": "s", "depth_scale_m_per_unit": .001}), \
                     patch.object(rec, "resolve_mounting", return_value=({}, "sim")), \
                     patch.object(rec, "RobotReader"), patch.object(rec, "Recording") as writer:
                    cam.run()
                    if mode == "denied":
                        writer.assert_not_called()
                        self.assertIn("denied", events)
                    else:
                        self.assertEqual(writer.return_value.finish.call_args.args[0], mode, events)
                        self.assertEqual("saved" in events, mode == "complete")


class PreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def mock(self, *args, **kwargs):
        obj = patch.object(*args, **kwargs)
        self.addCleanup(obj.stop)
        return obj.start()

    def setUp(self):
        w = self.w = Workstation(parse_args(["--demo"]))
        self.addCleanup(w.close)
        w.timer.stop()
        v = self.v = w.vision
        v.timer.stop()
        c = self.c = w.coordinator
        self.dispatch = self.mock(PVWorkstation, "run_async")
        self.mock(Camera, "start")
        self.mock(w, "locked", False)
        self.mock(v, "locked", False)
        self.mock(c, "demo", False)
        self.mock(c.master, "initialized", True)
        self.mock(c, "preparation_done", True)
        self.mock(c, "session_ok", True)
        self.mock(c, "teleop_running", False)
        self.mock(c.ur, "connected", True)
        self.mock(c.ur, "ip", "sim")
        self.mock(c.gripper, "feedback_is_fresh", return_value=True)
        self.mock(w.db, "fresh", return_value=SimpleNamespace(
            remote=True, safety="NORMAL", mode="RUNNING", program_running=True))
        self.mock(v, "worker", None)
        v.set_state("idle")
        w.buttons()

    def open_preview(self, ip="sim"):
        self.w.main_tabs.setCurrentIndex(1)
        self.v.power.click()
        self.v.worker.start.assert_called_once()
        self.v.handle_event("camera", (dict(name="test", serial="x", color_fps=30), {}, ip, ""))

    def test_teleop_stop_then_record(self):
        w, v, c = self.w, self.v, self.c
        self.assertTrue(w.main_tabs.isTabEnabled(1))
        c.teleop_running = True
        w.buttons()
        self.open_preview()
        self.assertFalse(v.tabs.button(1).isEnabled())
        self.assertFalse(v.record.isEnabled())
        self.assertFalse(v.connect_ur.isEnabled())
        self.assertTrue(w.btn_stop_teleop.isEnabled())
        w.main_tabs.setCurrentIndex(0)
        w.btn_stop_teleop.click()
        self.assertEqual(self.dispatch.call_args.args[0], "停止遥操作")
        c.teleop_running = False
        w.buttons()
        w.main_tabs.setCurrentIndex(1)
        v.tick()
        self.assertEqual(v.worker.commands.get_nowait()[0], "connect")
        v.handle_event("connected", "sim")
        self.assertFalse(v.record.isEnabled())
        self.assertTrue(w.btn_start_teleop.isEnabled())
        w.btn_start_teleop.click()
        self.assertEqual(self.dispatch.call_args.args[0], "启动遥操作")
        c.teleop_running = True
        w.buttons()
        settle(v.worker.gate)
        v.tick()
        self.assertFalse(v.record.isEnabled())
        c.teleop_running = False
        w.buttons()
        self.assertFalse(v.record.isEnabled())
        settle(v.worker.gate)
        v.tick()
        self.assertTrue(v.record.isEnabled(), v.tip.text())
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            v.record.click()
        self.assertEqual(v.worker.commands.get_nowait()[0], "start")
        self.dispatch.reset_mock()
        for state in ("arming", "recording", "saving"):
            v.set_state(state)
            self.assertFalse(w.btn_start_teleop.isEnabled())
            self.assertFalse(w.btn_prepare.isEnabled())
            self.assertFalse(w.main_tabs.isTabEnabled(4))
            self.assertFalse(w.btn_start_replay.isEnabled())
            w.run_async("启动遥操作", None)
            self.dispatch.assert_not_called()
        v.set_state("ready")
        self.assertTrue(w.btn_start_teleop.isEnabled())

    def test_wrong_ip(self):
        self.open_preview("other")
        self.v.tick()
        self.assertFalse(self.v.connect_ur.isEnabled())
        self.assertIn("不一致", self.v.tip.text())

    def test_no_bypass_after_confirmation(self):
        self.open_preview()
        v = self.v
        v.set_state("ready")
        settle(v.worker.gate)
        v.refresh_capture()
        def changed(*args, **kwargs):
            self.c.teleop_running = True
            self.w.buttons()
            return QMessageBox.Yes
        with patch.object(QMessageBox, "question", side_effect=changed) as box:
            v.toggle_record()
            box.assert_called_once()
        self.assertTrue(v.worker.commands.empty())
        self.assertFalse(v.record.isEnabled())

    def test_camera_only(self):
        self.v.opts.camera_only = True
        self.open_preview(None)
        self.assertFalse(self.v.record.isEnabled())
        self.c.ur.connected = self.c.master.initialized = False
        self.w.buttons()
        self.assertTrue(self.v.record.isEnabled())
        self.assertIn("未监测", self.v.badge.text())
