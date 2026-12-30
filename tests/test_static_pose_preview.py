"""Read-only log and simulated UI checks. Never create a hardware session."""
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication, QFileDialog
from GUI_redhandle import Workstation, parse_args, PVWorkstation
from handle_static import PosePreview, references


class PoseTests(unittest.TestCase):
    def test_real_references(self):
        root = Path(__file__).resolve().parents[1] / "handle_trials"
        for folder, label in [("223834_606357", "AB"), ("223926_314090", "BA")]:
            p = root / ("fused_20261228_" + folder) / "trial.npz"
            if not p.exists():
                self.skipTest("可选本地回放日志不存在")
            refs = references(p)
            with np.load(p) as data:
                self.assertEqual(len(refs), 5)
                for i, ref in enumerate(refs, 1):
                    self.assertEqual(ref["label"], f"{label}{i:02d}")
                    self.assertAlmostEqual(ref["opening"], data["opening"][ref["row"]])
                    np.testing.assert_allclose(ref["rotvec_rad"], data["tcp"][ref["row"], 3:])

    def test_window(self):
        monitor = PosePreview()
        def update(t, gap=.18, pos=0., vel=0., qd=0.):
            return monitor.update(t, [pos]+[0.]*5, [qd]*6, [vel]+[0.]*5, gap, t)
        for i in range(10):
            self.assertEqual(update(i/10), "等待停稳")
        self.assertEqual(update(1.), "已静止")
        self.assertIn("变化", update(1.1, .25))
        self.assertEqual(update(1.2, vel=.002), "运动中")
        self.assertEqual(update(1.3, qd=.01), "运动中")
        for i in range(14, 26):
            msg = update(i/10, None)
        self.assertIn("夹爪待核实", msg)
        self.assertEqual(update(2.6, pos=.001), "位姿或开度变化")
        self.assertEqual(update(3.8), "等待停稳")
        for _ in range(3):
            self.assertEqual(update(3.8), "反馈未更新")
        self.assertEqual(update(4., pos=np.nan), "反馈无效")

    def log(self, with_gap=True):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        p = Path(tmp.name) / "trial.npz"
        p.with_suffix(".json").write_text('{"direction":"B_to_A","mode":"fused"}')
        tcp = np.zeros((7,6))
        tcp[:, 5] = np.deg2rad(np.arange(7))
        np.savez(p, tcp=tcp, phase=[1,2,2,2,2,2,3], robot_s=np.arange(7),
                 theta_ref_rad=np.deg2rad([0,0,7,24,40,47,47]),
                 **({"opening":np.full(7,.1874)} if with_gap else {}))
        return p

    def test_legacy(self):
        self.assertTrue(all(x["opening"] is None for x in references(self.log(False))))

    def test_monitor_during_teleop(self):
        app = QApplication.instance() or QApplication([])
        w = Workstation(parse_args(["--demo"]))
        self.addCleanup(w.close)
        w.timer.stop()
        w.vision.timer.stop()
        c, panel = w.coordinator, w.trial.static
        with patch.object(PVWorkstation, "run_async") as dispatch, \
             patch.object(PVWorkstation, "refresh_status"), \
             patch.object(w, "locked", False), patch.object(c, "teleop_running", True), \
             patch.object(c.ur, "connected", True), \
             patch.object(c.gripper, "feedback_is_fresh", return_value=True) as fresh, \
             patch.object(c.gripper, "get_actual_opening", return_value=.185), \
             patch.object(QFileDialog, "open", autospec=True) as show_picker, \
             patch("GUI_redhandle.feedback") as feedback:
            w.buttons()
            self.assertTrue(w.main_tabs.isTabEnabled(4))
            w.main_tabs.setCurrentIndex(4)
            panel.pick.click()
            show_picker.assert_called_once()
            dialog = panel.findChild(QFileDialog)
            self.assertFalse(dialog.testOption(QFileDialog.Option.DontUseNativeDialog))
            self.assertEqual(dialog.fileMode(), QFileDialog.FileMode.ExistingFile)
            self.assertEqual(dialog.nameFilters(), ["回放记录 (trial.npz)"])
            dialog.fileSelected.emit(str(self.log()))
            self.assertIn("0.1874", panel.target_opening.text())
            self.assertFalse(panel.start.isEnabled())
            self.assertFalse(w.trial.start.isEnabled())
            self.assertFalse(w.trial.zero_ft.isEnabled())
            self.assertTrue(w.btn_stop_teleop.isEnabled())
            for i in range(9):
                feedback.return_value = (i*.15,)+((0.,)*6,)*5
                w.refresh_status()
            self.assertIn("0.1850", panel.actual_opening.text())
            self.assertIn("已静止", panel.comparison.text())
            panel.refs.setCurrentIndex(3)
            self.assertEqual(panel.name.text(), "BA03")
            self.assertIn("0.0524", panel.target.text())
            self.assertIn("0.0000", panel.actual.text())
            self.assertIn("3.00°", panel.comparison.text())
            panel.begin()
            dispatch.assert_not_called()
            fresh.return_value = False
            w.refresh_status()
            self.assertIn("反馈未更新", panel.comparison.text())
            self.assertNotIn("0.1850", panel.actual_opening.text())
            c.teleop_running = False
            w.buttons()
            self.assertTrue(panel.start.isEnabled())
            c.ur.connected = False
            w.refresh_status()
            self.assertIn("等待 RTDE", panel.comparison.text())
            self.assertIn("0.1874", panel.target_opening.text())
            panel.refs.setCurrentIndex(0)
            self.assertNotIn("0.1874", panel.target_opening.text())
            dispatch.assert_not_called()
