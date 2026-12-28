"""第五栏加载和按钮状态回归。仅使用本地文件，拦截任务提交，不调用设备。"""
import os
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication, QMessageBox
from GUI_redhandle import Workstation, parse_args


class PlaybackUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        args = parse_args(["--demo"])
        args.offline = True
        self.w = Workstation(args)
        self.w.timer.stop()
        self.addCleanup(self.w.close)
        self.t = self.w.trial
        self.c = self.w.coordinator
        self.w.main_tabs.setCurrentIndex(4)
        self.dispatch = self.mock(self.w, "run_async")

    def mock(self, obj, name, *args, **kwargs):
        p = patch.object(obj, name, *args, **kwargs)
        self.addCleanup(p.stop)
        return p.start()

    def load(self, pattern):
        path = next(Path(__file__).resolve().parents[1].glob(pattern), None)
        if path is None:
            self.skipTest(f"缺少本地示例 {pattern}")
        self.t.load_path(path)
        self.assertFalse(self.t.start.isEnabled())
        deadline = time.monotonic() + 30
        while self.t.loading and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.01)
        self.assertEqual(self.t.source, path.resolve(), self.t.state.text())

    def simulate_connections(self):
        # 只改变按钮读取的状态，后台 Dashboard 保持内存模拟模式。
        self.mock(self.w, "locked", False)
        self.mock(self.w, "offline", False)
        self.mock(self.c, "demo", False)
        self.status = self.mock(self.w.db, "fresh", return_value=None)
        self.mock(self.c.ur, "connected", True)
        self.mock(self.c, "session_ok", True)
        self.fresh = self.mock(self.c.gripper, "feedback_is_fresh", return_value=True)
        self.mock(self.c.gripper, "get_actual_opening", return_value=1.0)
        self.status.return_value = SimpleNamespace(
            remote=True, safety="NORMAL", mode="RUNNING", program_running=True)
        self.w.buttons()

    def test_loaded_then_connected(self):
        self.load("autonomous_tasks/auto_A_to_B_*/autonomous_task.npz")
        self.assertIn("开始自主回放", self.t.start.text())
        self.assertFalse(self.t.start.isEnabled())
        self.assertTrue(self.t.retreat_speed.isEnabled())
        self.assertTrue(self.t.take.isHidden())
        self.assertIn("离线", self.t.reason.text())
        self.simulate_connections()
        self.assertTrue(self.t.start.isEnabled())
        self.t.follow.setChecked(True)
        self.assertFalse(self.t.start.isEnabled())
        self.assertIn("主端", self.t.reason.text())
        self.t.follow.setChecked(False)
        self.assertTrue(self.t.start.isEnabled())
        self.fresh.return_value = False
        self.w.buttons()
        self.assertFalse(self.t.start.isEnabled())
        self.assertIn("夹爪", self.t.reason.text())
        self.fresh.return_value = True
        self.w.buttons()
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            self.t.start.click()
        self.dispatch.assert_called_once()
        self.assertEqual(self.dispatch.call_args.args[0], self.t.job)
        self.status.return_value = None
        self.w.buttons()
        self.assertFalse(self.t.start.isEnabled())
        self.assertIn("Dashboard", self.t.reason.text())

    def test_switch_files_and_release(self):
        self.simulate_connections()
        self.load("handle_tasks/grasp_A_to_B_*/full_task.npz")
        self.assertTrue(self.t.start.isEnabled())
        self.assertTrue(self.t.speed.isEnabled())
        self.assertFalse(self.t.retreat_speed.isEnabled())
        self.assertFalse(self.t.take.isHidden())
        self.mock(self.c.ur, "connected", False)
        self.w.buttons()
        self.assertFalse(self.t.start.isEnabled())
        self.assertIn("RTDE", self.t.reason.text())
        self.c.ur.connected = True
        self.w.buttons()
        self.assertTrue(self.t.start.isEnabled())
        self.load("teach_records/teach_ordinary_*.npz")
        self.assertFalse(self.t.start.isEnabled())
        self.assertIn("主端", self.t.reason.text())
        self.mock(self.c.master, "initialized", True)
        self.w.buttons()
        self.assertTrue(self.t.start.isEnabled())
        self.assertTrue(self.w.btn_start_replay.isEnabled())
        self.dispatch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
