"""Static capture regression tests. All network and hardware receivers are replaced."""
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
from handle_static import references
from handle_static_panel import acquire
import handle_force_analysis as analysis


class Receiver:
    """Only receive-side APIs exist on the fake."""
    def __init__(self, angle=0., move=False):
        self.tick = 0
        self.angle = angle
        self.moving = move
        self.closed = False

    def isConnected(self): return not self.closed
    def getSafetyMode(self): return 1
    def getRobotMode(self): return 7
    def getTimestamp(self):
        self.tick += 1
        return 200 + ((self.tick-1)//2)*.02

    def getActualQ(self): return [0.]*6
    def getActualQd(self): return [.1 if self.moving else 0.] + [0.]*5
    def getActualTCPPose(self): return [.1,.2,.3,0.,self.angle,0.]
    def getActualTCPSpeed(self): return [0.]*6
    def getActualTCPForce(self): return [self.angle + self.tick*.001,2.,3.,.11,.12,.13]
    def getPayload(self): return 1.2
    def getPayloadCog(self): return [.01,.02,.03]
    def disconnect(self): self.closed = True


def run_fake(root, receiver, name="S01", existing=False, early=False, seconds=6):
    stop = threading.Event()
    c = SimpleNamespace(demo=False, active=False, saving=False, halt=threading.Event(),
                        ur=SimpleNamespace(connected=existing, ip="fake", rtde_r=receiver),
                        dashboard=SimpleNamespace(fresh=lambda:None),ready=lambda s:True,
                        gripper=SimpleNamespace(feedback_is_fresh=lambda:existing,
                                                get_actual_opening=lambda:.185))
    cfg = dict(name=name, ip="fake", requested_s=seconds,
               receiver="existing" if existing else "receive_only")
    def event(kind, v):
        if early and kind=="live" and v[1]>20:
            stop.set()
    with patch("handle_static_panel.ur_pv.rtde_receive",
               SimpleNamespace(RTDEReceiveInterface=lambda *a:receiver)), patch.object(stop, "wait"):
        acquire(c, cfg, root, stop, event)
    return next(root.glob(f"static_{name}_*/trial.npz"))


class StaticTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_capture_comparison_and_export(self):
        a, b = Receiver(), Receiver(.47)
        p = run_fake(self.root,a)
        q = run_fake(self.root,b,"S02",existing=True)
        self.assertTrue(a.closed)
        self.assertFalse(b.closed)
        with np.load(p, allow_pickle=False) as z:
            self.assertTrue(np.isnan(z["opening"]).all())
            self.assertFalse(z["executable"].item())
            self.assertEqual(z["tcp"].shape, (301,6))
        runs, errors = analysis.batch([p,q],relative=True)
        self.assertFalse(errors)
        self.assertFalse(runs[0].report["settings"]["relative"])
        rows = analysis.pose_table(runs)
        self.assertEqual(rows[1]["opening"],.185)
        self.assertAlmostEqual(rows[1]["delta_to_first_deg"], np.degrees(.47))
        self.assertAlmostEqual(rows[0]["Fx_N_raw_drift"],.48)
        self.assertEqual(rows[0]["review"],"未触发提示")
        target = analysis.export(runs,self.root)
        self.assertTrue((target/"static_comparison.png").stat().st_size > 1000)
        with (target/"static_poses.csv").open(encoding="utf-8-sig") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 2)

    def test_manual_stop_movement_and_interrupt(self):
        path = run_fake(self.root,Receiver(move=True),early=True)
        r = analysis.analyze(path)
        self.assertEqual(r.report["static"]["termination"],"manual")
        self.assertTrue(r.report["static"]["pose"]["motion_flag"])
        b = Receiver()
        b.isConnected = lambda:b.tick < 40
        with self.assertRaises(RuntimeError):
            run_fake(self.root,b,"S02")
        self.assertTrue(b.closed)
        path = next(self.root.glob("static_S02_*/trial.json"))
        meta = json.loads(path.read_text(encoding="utf8"))
        self.assertEqual(meta["termination"],"interrupted")
        self.assertEqual(meta["samples"],20)
        self.assertEqual(meta["sent"],0)
        with self.assertRaises(ValueError):
            run_fake(self.root,Receiver(),"../../invalid")

    def test_reference(self):
        for prefix,label in (("193936", "AB"),("194039","BA")):
            p = next(analysis.TRIALS.glob(f"fused_20261227_{prefix}*/trial.npz"), None)
            if not p:
                self.skipTest("历史实验不在默认位置")
            items = references(p)
            self.assertEqual([i["label"] for i in items], [f"{label}0{i}" for i in range(1,6)])
            self.assertAlmostEqual(items[1]["progress_deg"],7.,delta=.15)
            self.assertAlmostEqual(items[-1]["progress_deg"],47.445,delta=.01)

    def test_ui(self):
        os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
        from PySide6.QtWidgets import QApplication
        from GUI_redhandle import Workstation, parse_args
        app = QApplication.instance() or QApplication([])
        args = parse_args(["--demo"])
        args.offline = True
        w = Workstation(args)
        self.addCleanup(w.close)
        w.timer.stop()
        w.main_tabs.setCurrentIndex(4)
        s = w.trial.static
        self.assertFalse(s.start.isEnabled())

        def wait(done):
            deadline = time.monotonic()+20
            while not done() and time.monotonic()<deadline:
                app.processEvents()
                time.sleep(.01)
            self.assertTrue(done())

        # Retain the in-memory Dashboard and fake the sole receiver factory.
        rx = Receiver()
        with patch("handle_static_panel.ur_pv.rtde_receive",SimpleNamespace(
                RTDEReceiveInterface=lambda *a:rx)), patch.object(w,"locked",False), \
                patch.object(w,"offline",False), patch.object(w.coordinator,"demo",False):
            w.buttons()
            w.trial.directory.setText(str(self.root))
            w.trial.record.setChecked(False)
            self.assertTrue(w.trial.zero_ft.isChecked())
            self.assertFalse(s.start.isEnabled())
            w.trial.zero_ft.setChecked(False)
            self.assertTrue(s.start.isEnabled())
            s.duration.setValue(6)
            s.start.click()
            self.assertTrue(s.finish.isEnabled())
            self.assertFalse(w.trial.start.isEnabled())
            self.assertFalse(w.main_tabs.isTabEnabled(0))
            wait(lambda: not w.worker_running)
            self.assertTrue(rx.closed)
            self.assertTrue((w.trial.folder/"trial.npz").is_file())
        w.buttons()
        run_fake(self.root,Receiver(.4),"S02")
        w.main_tabs.setCurrentIndex(5)
        f = w.force
        f.root = self.root
        f.kind.setCurrentIndex(1)
        self.assertEqual(len(f.selected()),2)
        f.start.click()
        wait(lambda: f.job is None)
        self.assertEqual(f.table.rowCount(),6)
        i = f.view.findData("static_comparison")
        self.assertGreaterEqual(i,0)
        f.view.setCurrentIndex(i)
        self.assertEqual(len(f.canvas.figure.axes),2)


if __name__ == "__main__":
    main()
