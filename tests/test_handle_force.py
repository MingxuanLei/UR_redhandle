"""Offline V2.7 tests. No hardware or control imports in the analysis path."""
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

import handle_force_analysis as a
from handle_force_filter import process


class ForceTests(unittest.TestCase):
    def test_validation(self):
        w = np.ones((20,6))
        t = np.arange(20)*.02
        with self.assertRaises(ValueError):
            process(t[::-1], w, 4., True, [])
        with self.assertRaises(ValueError):
            process(t, w, 30., True, [])
        t[10:] += 1.
        w[10:] *= 100
        notes = []
        y, qc, _ = process(t, w, 4., True, notes)
        self.assertEqual(qc["gaps"], 1)
        self.assertTrue(notes)
        np.testing.assert_allclose(w, y)

    def test_no_model_and_invalid_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"trial.npz"
            np.savez(p, robot_s=np.arange(20)*.02, wrench=np.ones((20,6)))
            r = a.analyze(p)
            self.assertIsNone(r.report["geometry"])
            self.assertEqual(r.stats[1]["stage"], "未分段")
            with self.assertRaises(ValueError):
                a.analyze(p, relative=True)
            np.savez(p, robot_s=np.arange(20)*.02, wrench=np.ones((20,5)))
            with self.assertRaises(ValueError):
                a.analyze(p)

    def test_real_trials(self):
        paths = [a.TRIALS/("fused_20261227_"+name)/"trial.npz"
                 for name in ("193936_746837","194039_517457")]
        if not all(p.exists() for p in paths):
            self.skipTest("缺少双向原始实验")
        runs, errors = a.batch(paths)
        self.assertFalse(errors)
        for i,r in enumerate(runs):
            self.assertEqual(r.report["samples"], [1930,1819][i])
            self.assertEqual(r.report["quality"]["isolated_over_8N"], [18,29][i])
            self.assertEqual(r.rotation.sum(), 306)
            self.assertAlmostEqual(r.stats[4]["raw_F_peak"], [10.125,12.775][i], places=3)
            self.assertAlmostEqual(r.stats[4]["raw_M_peak"], [.226,.331][i], places=3)
            self.assertEqual(r.report["geometry"]["best_shift_ms"], [114,112][i])
            d,m = r.data,r.rotation
            np.testing.assert_allclose(d["F_N"][m]**2, sum(d[k][m]**2 for k in ("Ft_N","Fr_N","Fa_N")))
            self.assertAlmostEqual(d["angle_deg"][m][0], [0.,47.445][i], delta=.5)
            self.assertAlmostEqual(d["angle_deg"][m][-1], [47.445,0.][i], delta=.5)
            rel = a.analyze(paths[i], cutoff=0, median3=False, relative=True)
            for k in a.COMPONENTS:
                self.assertAlmostEqual(np.median(rel.data[k][d["phase"]==1]),0.)
                np.testing.assert_array_equal(rel.data["raw_"+k],d["raw_"+k])
        np.testing.assert_allclose(*(r.report["geometry"]["n_A_to_B"] for r in runs))

    def test_offline_tab(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from PySide6.QtCore import Qt
        import time
        from GUI_redhandle import Workstation, parse_args
        app = QApplication.instance() or QApplication([])
        args = parse_args(["--demo"])
        args.offline = True
        w = Workstation(args)
        self.addCleanup(w.close)
        w.main_tabs.setCurrentIndex(5)
        f = w.force
        self.assertTrue(w.locked)
        self.assertTrue(f.isEnabled())
        for i in range(f.files.count()):
            item = f.files.item(i)
            if "fused_20261227_" not in item.data(Qt.UserRole):
                item.setCheckState(Qt.Unchecked)
        if len(f.selected()) != 2:
            self.skipTest("缺少双向原始实验")
        f.start.click()
        self.assertFalse(w.main_tabs.isTabEnabled(4))
        deadline = time.monotonic() + 30
        while f.job and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(.01)
        self.assertIsNone(f.job)
        self.assertEqual(len(f.runs), 2)
        self.assertGreaterEqual(f.view.findData("adaptive"), 0)
        self.assertGreaterEqual(f.view.findData("periodicity"), 0)
        self.assertGreaterEqual(f.view.findData("spikes"), 0)
        self.assertEqual(f.view.findData("joints"), -1)
        f.group.setCurrentIndex(1)
        f.table.setCurrentCell(4, 0)
        for i in range(f.view.count()):
            f.view.setCurrentIndex(i)
            app.processEvents()
            self.assertTrue(f.canvas.figure.axes)
        f.relative.setChecked(True)
        self.assertFalse(f.save.isEnabled())
        self.assertTrue(w.main_tabs.isTabEnabled(4))


if __name__ == "__main__":
    unittest.main()
