"""V2.7.5 offline tests. Temporary synthetic signals and simulated devices only."""
import os
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import handle_force_analysis as a
from handle_dynamic_background import CHANNELS
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")


class BackgroundTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def fake(self, name, shift=0., free=True, n=301, **change):
        folder = self.root/name
        folder.mkdir()
        t = np.linspace(0,6,n)
        theta = t*.14
        y = theta[:,None]*np.arange(1,7)[None,:]*.02 + shift
        meta = dict(mode="autonomous_v2_5",ip="mock",direction="A_to_B",sha256="a"*64,
                    completed=True,experiment_type="dynamic_free" if free else "contact",
                    result="完成",payload=dict(mass_kg=1.12,cog_m=[0,0,0]),
                    tcp_offset_m_rad=[0]*6,playback=dict(grasp_percent=100,rotation_percent=100,
                                                        retreat_percent=100,rotation_s=6))
        meta.update(change)
        (folder/"trial.json").write_text(json.dumps(meta),encoding="utf8")
        np.savez(folder/"trial.npz",theta_ref_rad=theta,robot_s=t,phase=np.full(n,2),
                 wrench=y,opening=np.full(n,.185),tcp=np.zeros((n,6)))
        return folder

    def test_interpolate_holdout_export(self):
        free = self.fake("free1")
        runs, errors = a.batch([self.fake("load",.4,False,287),free,self.fake("free2",.001)],
                               cutoff=0,median3=False,repair=False)
        self.assertFalse(errors)
        for r,delta in [(runs[0],.4),(runs[2],.001)]:
            for k in CHANNELS:
                np.testing.assert_allclose(r.data["comp_"+k],delta,atol=1e-9)
        self.assertEqual([r.report["background"]["role"] for r in runs],
                         ["contact","reference","validation"])
        with patch("handle_force_charts.save_charts"):
            out = a.export(runs,self.root)
        self.assertTrue((out/"background_summary.csv").exists())
        self.assertEqual(len(list(out.glob("background_*.json"))),1)
        self.assertIn("comp_Fx_N",(out/"01_load/signals.csv").read_text("utf-8-sig"))

    def test_reject(self):
        free=self.fake("free")
        changes=[dict(direction="B_to_A"),dict(sha256="b"*64),dict(completed=False),
                 dict(zero_requested=True),dict(tcp_offset_m_rad=[1]*6),
                 dict(playback=dict(grasp_percent=100,rotation_percent=50,retreat_percent=100,rotation_s=6))]
        runs,errors=a.batch([free,self.fake("copy")]+[self.fake(str(i),.3,False,**d) for i,d in enumerate(changes)])
        self.assertFalse(errors)
        for r in runs[1:]:
            self.assertNotIn("comp_Fx_N",r.data)
            self.assertEqual(r.report["background"]["role"],"unmatched")

    def test_zero_pose(self):
        def zero(x):
            return dict(success=True,before=dict(tcp=[x,0,0,0,0,0]))
        runs,_=a.batch([self.fake("free",ft_zero=zero(0)),self.fake("load",.2,False,ft_zero=zero(.1))])
        self.assertIn("清零位姿",runs[1].report["background"]["message"])

    def test_local_logs_and_charts(self):
        from handle_force_charts import Figure, draw
        for name in ("fused_20261228_223834_606357","fused_20261228_223926_314090"):
            p=a.TRIALS/name
            if not p.exists():
                self.skipTest("本地历史实验不存在")
            meta=json.loads((p/"trial.json").read_text("utf-8-sig"))
            meta.update(experiment_type="dynamic_free",completed=True)
            folder=self.root/name
            folder.mkdir()
            (folder/"trial.json").write_text(json.dumps(meta),encoding="utf8")
            with np.load(p/"trial.npz") as z:
                arrays=dict(z)
            arrays["wrench"]=np.zeros_like(arrays["wrench"])
            np.savez(folder/"trial.npz",**arrays)
            runs,errors=a.batch([folder,p])
            self.assertFalse(errors)
            r=runs[1]
            self.assertEqual(r.report["background"]["role"],"contact")
            for k in ("Fr_N","Fa_N","Ft_N","tau_Nm"):
                np.testing.assert_allclose(r.data["comp_"+k][r.rotation],r.data[k][r.rotation])
            for key,n in [("background",6),("background_projection",4)]:
                fig=Figure()
                draw(fig,key,r,runs)
                self.assertEqual(len(fig.axes),n)

    def test_gui(self):
        from PySide6.QtWidgets import QApplication
        from GUI_redhandle import Workstation,parse_args
        from handle_autonomous import load_auto
        app=QApplication.instance() or QApplication([])
        args=parse_args(["--demo"])
        args.offline=True
        w=Workstation(args)
        self.addCleanup(w.close)
        w.timer.stop()
        trial=w.trial
        self.assertFalse(trial.experiment.isEnabled())
        path=next((a.ROOT/"autonomous_tasks").glob("*/autonomous_task.npz"),None)
        if path:
            with patch.object(w,"locked",False):
                trial.plan=load_auto(path)
                trial.refresh()
                trial.record.setChecked(False)
                trial.experiment.setCurrentIndex(1)
                self.assertTrue(trial.record.isChecked())
                self.assertFalse(trial.record.isEnabled())
                self.assertIn("动态空载",trial.start.text())
                self.assertFalse(trial.start.isEnabled())
        self.fake("free")
        self.fake("load",.3,False)
        w.main_tabs.setCurrentIndex(5)
        f=w.force
        f.root=self.root
        f.kind.setCurrentIndex(3)
        f.start.click()
        deadline=time.monotonic()+15
        while f.job and time.monotonic()<deadline:
            app.processEvents()
            time.sleep(.01)
        self.assertEqual(f.view.currentData(),"background")
        self.assertEqual(len(f.canvas.figure.axes),6)

    def test_simulated_replay(self):
        from tests.test_handle_autonomous import Sim
        from handle_autonomous import load_auto
        import handle_fused_replay as replay
        path=next((a.ROOT/"autonomous_tasks").glob("*/autonomous_task.npz"),None)
        if not path:
            self.skipTest("无本地自主任务")
        task=load_auto(path)
        sim=Sim(task,100,100,"")
        sim.session=None
        with patch.object(replay,"time",SimpleNamespace(monotonic=lambda:sim.t)):
            self.assertTrue(replay.run_fused(sim,task,True,self.root,sim,sim.send,100,
                                             retreat_percent=100,dynamic_free=True))
        meta=json.loads(next(self.root.glob("free_*/trial.json")).read_text("utf8"))
        self.assertEqual(meta["experiment_type"],"dynamic_free")
        self.assertTrue(meta["completed"])
        self.assertTrue({0,1,2,3,4,5}<=set(sim.data["phase"]))
