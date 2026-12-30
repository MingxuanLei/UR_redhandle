"""Only offline logs, synthetic arrays and Qt widgets. No hardware commands."""
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication
import handle_force_analysis as a
import handle_dynamic_background as b
from handle_zero_guide import pose_delta,read_reference,compare_value
from tests import test_dynamic_background as fixtures


class Tests(unittest.TestCase):
    fake = fixtures.BackgroundTests.fake

    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)

    def test_repeats(self):
        from handle_force_charts import Figure, draw, views
        paths=[self.fake("base"),self.fake("v1",.001),self.fake("v2",.002),
               self.fake("duplicate",.002),self.fake("contact",.04,False)]
        runs,errors=a.batch(paths,cutoff=0,repair=False,median3=False)
        self.assertFalse(errors)
        bg=[r.report["background"] for r in runs]
        self.assertEqual([e["role"] for e in bg],["reference","validation","validation","unmatched","contact"])
        self.assertIn("重复",bg[3]["message"])
        group=bg[0]["repeatability"]
        self.assertEqual(group["count"],3)
        self.assertAlmostEqual(group["F_N"]["spread_rms"],np.sqrt(3)*.001)
        self.assertAlmostEqual(bg[2]["after"]["M_Nm"]["rms"],np.sqrt(3)*.002)
        self.assertNotIn("validation_gain_pct",bg[-1])
        self.assertIn("free_validation",views(runs[0],runs))
        fig=Figure()
        draw(fig,"free_validation",runs[0],runs)
        self.assertEqual([len(ax.lines) for ax in fig.axes],[3,2,3,2])
        with patch("handle_force_charts.save_charts"):
            out=a.export(runs,self.root)
        self.assertEqual(len((out/"free_validation.csv").read_text("utf-8-sig").splitlines()),5)

    def test_legacy_override_and_incomplete(self):
        f=self.fake("base",free=False)
        file=f/"trial.json"
        meta=json.loads(file.read_text())
        del meta["experiment_type"],meta["completed"]
        meta["result"]="任务回放完成"
        file.write_text(json.dumps(meta))
        old=file.read_bytes()
        bad=self.fake("incomplete",.2,False,completed=False)
        runs,err=a.batch([f,bad,self.fake("load",.2,False)],overrides={f/"trial.npz":b.FREE,bad/"trial.npz":b.FREE})
        self.assertFalse(err)
        self.assertEqual(runs[0].report["original_type"],"legacy")
        self.assertEqual(runs[1].report["background"]["role"],"unmatched")
        self.assertEqual(runs[2].report["background"]["role"],"contact")
        self.assertEqual(file.read_bytes(),old)
        self.assertNotIn("repeatability",runs[0].report["background"])

    def test_separate_conditions(self):
        r,_=a.batch([self.fake("base"),self.fake("other",.1,direction="B_to_A"),
                     self.fake("tool",.2,tcp_offset_m_rad=[.01]*6)])
        for x in r:
            self.assertNotIn("repeatability",x.report["background"])
        self.assertIn("TCP",r[-1].report["background"]["message"])

    def test_pose(self):
        mm,deg=pose_delta([0,0,0,0,0,np.pi],[.004,0,0,0,0,-np.pi])
        self.assertAlmostEqual(mm,4)
        self.assertAlmostEqual(deg,0)
        with self.assertRaises(ValueError):
            pose_delta([0]*6,[np.nan]*6)
        with self.assertRaises(ValueError):
            read_reference(self.fake("nozero")/"trial.npz")
        self.assertEqual(compare_value(None,[0]*6),"未知")
        self.assertEqual(compare_value([0]*6,[.01]*6),"不同")

    def test_manual_gui(self):
        from handle_force_panel import ForcePanel
        app=QApplication.instance() or QApplication([])
        p=ForcePanel()
        self.addCleanup(p.close)
        f=self.fake("contact",free=False)
        self.fake("static",mode=a.MODE)
        p.root=self.root
        p.scan()
        p.files.setCurrentRow(0)
        p.role.setCurrentIndex(2)
        self.assertIn("手动·动态空载",p.files.currentItem().text())
        p.scan()
        self.assertEqual(p.role.currentData(),b.FREE)
        with patch.object(p,"begin") as begin:
            p.analyze()
            self.assertEqual(begin.call_args.kwargs["overrides"],{str(f/"trial.npz"):b.FREE})
        p.role.setCurrentIndex(0)
        self.assertFalse(p.overrides)
        p.files.setCurrentRow(1)
        self.assertFalse(p.role.isEnabled())

    def test_preview(self):
        from GUI_redhandle import Workstation,parse_args
        app=QApplication.instance() or QApplication([])
        args=parse_args(["--demo"])
        args.offline=True
        w=Workstation(args)
        self.addCleanup(w.close)
        w.timer.stop()
        w.vision.timer.stop()
        t=w.trial
        from handle_autonomous import load_auto
        path=next((a.ROOT/"autonomous_tasks").glob("*/autonomous_task.npz"),None)
        if not path:
            self.skipTest("缺少自主任务")
        t.plan=load_auto(path)
        f=self.fake("contact",free=False,direction=t.plan.info["direction"],sha256=t.plan.sha,
                    initial_opening=.995,ft_zero=dict(success=True,before=dict(tcp=[0]*6)))
        t.refresh()
        t.experiment.setCurrentIndex(1)
        t.zero_guide.load(f/"trial.npz")
        self.assertIn("等待有效反馈",t.zero_guide.summary.text())
        rx=SimpleNamespace(getPayload=lambda:1.12,getPayloadCog=lambda:[0]*3)
        with patch.object(t.c.ur,"connected",True),patch.object(t.c.ur,"rtde_r",rx),patch.object(w,"run_async") as send:
            for i in range(10):
                t.static.preview(.15*i,[.008]+[0]*5,[0]*6,[0]*6,sample={"opening":.995})
            t.refresh()
            msg=t.zero_guide.summary.text()
            for word in ("已静止","8.00 mm","清零位姿","质量一致"):
                self.assertIn(word,msg)
            self.assertFalse(t.start.isEnabled())
            t.speed.setValue(50)
            t.refresh()
            self.assertIn("速度",t.zero_guide.summary.text())
            send.assert_not_called()
        t.clear()
        self.assertIsNone(t.zero_guide.ref)
        self.assertTrue(t.zero_guide.isHidden())
