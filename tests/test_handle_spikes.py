"""Offline V2.7.4 regression with synthetic events and read-only local trials."""
import csv
import json
import os
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import handle_force_analysis as analysis
from handle_force_filter import process
from handle_force_spikes import screen, write_events


class SpikeTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(101)*.02
        self.p = np.zeros(101)
        self.x = np.zeros((101,6))
        self.aux = dict(joint_current=self.x.copy(),joint_target_moment=self.x.copy())

    def detect(self,**kw):
        self.aux.setdefault("wrench_raw", self.x + 20000)
        return screen(self.t,self.p,self.x,self.aux,{},**kw)

    def test_low_amplitude_spikes_restore_only_flagged_group(self):
        self.x[20,0] = 1.6
        self.x[20,3] = .002
        self.x[50,5] = .04
        self.x[80,0] = .15
        initial = self.x.copy()
        out,d,a = self.detect()
        self.assertEqual(a["corrected"],2)
        self.assertEqual(d["repaired_flag"].sum(),2)
        self.assertEqual(out[20,0],0)
        self.assertEqual(out[20,3],.002)
        self.assertEqual(out[50,5],0)
        self.assertEqual(out[80,0],.15)
        np.testing.assert_array_equal(initial,self.x)
        unchanged,_,mark = self.detect(repair=False)
        self.assertEqual((mark["corrected"],mark["eligible"]),(0,2))
        np.testing.assert_array_equal(initial,unchanged)

    def test_multiframe_contact_and_joint_evidence(self):
        self.x[15:18,0] = 7
        self.x[[35,55,75],0] = 4
        self.aux["joint_current"][34,0] = 2
        self.aux["joint_target_moment"][55,1] = 4
        self.aux["wrench_raw"] = self.x.copy()
        self.aux["wrench_raw"][75] = 0
        out,_,a = self.detect()
        np.testing.assert_array_equal(out,self.x)
        self.assertEqual(a["reasons"]["关节同期突变"],2)
        self.assertEqual(a["reasons"]["连续异常"],3)
        self.assertEqual(a["reasons"]["法兰未同步"],1)

    def test_boundary_gap_and_phase(self):
        self.t[60:] += 1.
        self.p[40:] = 2
        self.x[[0,39,40,59,60,100],1] = 8.
        fixed,_,a = self.detect()
        self.assertEqual(a["reasons"]["边界"],6)
        np.testing.assert_array_equal(fixed,self.x)
        y,q,_ = process(self.t,self.x,4,True,[],phase=self.p,repaired=fixed)
        self.assertEqual(q["gaps"],1)
        np.testing.assert_allclose(y,0.)
        self.x[40:] = 2
        self.x[:40] = 0
        y,_,_ = process(self.t,self.x,4,True,[],phase=self.p)
        np.testing.assert_allclose(y,self.x,atol=1e-9)

    def test_missing_sources_and_short_segments(self):
        self.x[80,1] = 12.
        out,_,a = screen(self.t,self.p,self.x,{}, {})
        self.assertEqual(a["reasons"]["对照不足"],1)
        np.testing.assert_array_equal(out,self.x)
        self.aux["joint_current"][80] = np.nan
        self.assertEqual(self.detect()[2]["corrected"],0)
        self.p[:4] = 1
        self.assertEqual(self.detect()[2]["unassessed"],4)
        with self.assertRaises(ValueError):
            self.detect(factor=0)

    def test_period_and_first_torque(self):
        self.x[[5,46,87],1] = 3.
        q = np.full_like(self.x,np.nan)
        q[5], q[12] = 0.,1.
        self.aux["joint_torque"] = q
        _,d,a = self.detect()
        self.assertEqual(a["intervals_820ms"],2)
        self.assertTrue(d["torque_initial_zero"][5])
        self.assertTrue((q[5]==0).all())
        self.p[50:] = 2
        self.assertEqual(self.detect()[2]["intervals_820ms"],1)

    def test_flange_transform_with_active_offset(self):
        offset = np.array([.1,.2,0.])
        R = Rotation.from_rotvec(np.column_stack([self.t,self.t*0,self.t*0]))
        tcp = np.zeros_like(self.x)
        tcp[:,3:] = (R*Rotation.from_rotvec(offset)).as_rotvec()
        self.x[:,0] = np.cos(self.t)
        raw = self.x.copy()
        bias = np.array([100,-200,21000])
        raw[:,:3] = R.inv().apply(self.x[:,:3]-[0,0,13])+bias
        aux = dict(tcp=tcp,wrench_raw=raw)
        meta = dict(tcp_offset_m_rad=[0,0,.2,*offset])
        _,_,a = screen(self.t,self.p,self.x,aux,meta)
        np.testing.assert_allclose(a["flange"]["bias_N"],bias,atol=1e-8)
        self.assertAlmostEqual(a["flange"]["k_N"],-13)
        tcp[:]=0
        self.assertNotIn("k_N",screen(self.t,self.p,self.x,aux,meta)[2]["flange"])

    def test_legacy_and_event_export(self):
        self.x[20,0]=11
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder)/"trial.npz"
            np.savez(f,wrench=self.x,robot_s=self.t)
            original=f.read_bytes()
            r=analysis.analyze(f,median3=False,cutoff=0,repair=False)
            np.testing.assert_array_equal(r.data["Fx_N"],self.x[:,0])
            self.assertEqual(original,f.read_bytes())
            self.assertEqual(r.report["multi"]["isolated"],1)
            json.dumps(r.report,allow_nan=False)
            dest=f.with_suffix(".csv")
            write_events(dest,r.report["adaptive"])
            with dest.open(encoding="utf-8-sig") as stream:
                row=next(csv.DictReader(stream))
                self.assertEqual(row["index_0"],"20")
                self.assertEqual(row["decision"],"对照不足")

    def test_local_three_trials_and_gui(self):
        names = ["fused_20261228_223834_606357","fused_20261228_223926_314090",
                 "static_S01_20261228_223152_689706"]
        if not all((analysis.TRIALS/n/"trial.npz").exists() for n in names):
            self.skipTest("没有 12 月 28 日三组本地样本")
        os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
        from PySide6.QtWidgets import QApplication
        from PySide6.QtCore import Qt
        from GUI_redhandle import Workstation,parse_args
        app = QApplication.instance() or QApplication([])
        args=parse_args(["--demo"])
        args.offline=True
        w=Workstation(args)
        self.addCleanup(w.close)
        w.main_tabs.setCurrentIndex(5)
        f=w.force
        for i in range(f.files.count()):
            item=f.files.item(i)
            if Path(item.data(Qt.UserRole)).parent.name not in names:
                item.setCheckState(Qt.Unchecked)
        f.start.click()
        deadline=time.monotonic()+30
        while f.job and time.monotonic()<deadline:
            app.processEvents()
            time.sleep(.01)
        self.assertIsNone(f.job)
        self.assertEqual(len(f.runs),3)
        for i,r in enumerate(f.runs):
            f.group.setCurrentIndex(i)
            self.assertGreater(r.report["adaptive"]["corrected"],0)
            for k in ("adaptive","concurrence","periodicity","bias_check"):
                ix=f.view.findData(k)
                self.assertGreaterEqual(ix,0)
                f.view.setCurrentIndex(ix)
                app.processEvents()
                self.assertGreaterEqual(len(f.canvas.figure.axes),2)
            if r.path.parent.name==names[0]:
                self.assertTrue(r.data["repaired_flag"][[107,148]].all())
            else:
                self.assertEqual(r.data["repaired_flag"][-1],0)
                self.assertLess(r.data["F_N"][-1],.8)
        f.repair.setChecked(False)
        self.assertFalse(f.save.isEnabled())
