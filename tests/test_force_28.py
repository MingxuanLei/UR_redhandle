"""V2.8 numerical and chart regressions on synthetic data only."""
import json
from unittest.mock import patch
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

import handle_force_analysis as a
import handle_force_operation as op
from tests import test_dynamic_background as fixtures


class OperationTests(unittest.TestCase):
    fake = fixtures.BackgroundTests.fake
    setUp = fixtures.BackgroundTests.setUp

    def trail(self, name, free, direction="A_to_B", moving=False):
        folder = self.fake(name, free=free, direction=direction)
        file = folder/"trial.npz"
        with np.load(file) as items:
            data = dict(items)
        n = 321
        tcp = np.zeros((n,6))
        tcp[:,5] = np.minimum(np.arange(n)/300.,1.)
        tcp[:,0] = .1
        rot = Rotation.from_rotvec(tcp[:,3:])
        bias = np.array([.2,.3,.4,.02,-.03,.01]) * (1 if free else -2)
        if direction == "B_to_A":
            bias *= .7
        w = np.column_stack((rot.apply(bias[:3]),rot.apply(bias[3:])))
        if not free:
            w[80:125,1] += .8
        qd = np.zeros_like(tcp)
        if moving:
            qd[-1,2] = .1
        np.savez(file,theta_ref_rad=np.r_[data['theta_ref_rad'],np.zeros(20)],
                 robot_s=np.arange(n)/50.,phase=np.r_[data['phase'],np.full(20,5)],
                 opening=np.r_[data['opening'],np.ones(20)],tcp=tcp,wrench=w,qd_rad_s=qd)
        return folder

    def batch(self, paths):
        runs, errors = a.batch(paths,cutoff=0,median3=False,repair=False)
        self.assertFalse(errors)
        return runs

    def test_tool_bias_and_export(self):
        from handle_force_charts import views, draw, Figure
        paths = [self.trail("load",False), self.trail("other",True,"B_to_A"),
                 self.trail("base",True),self.trail("reverse",False,"B_to_A")]
        with patch.object(a,"geometry",return_value=({},dict(center_mm=[0,0,0],n_A_to_B=[0,0,1]))):
            # Trigger geometry lookup with synthetic target TCP samples.
            for p in paths:
                file=p/"trial.npz"
                with np.load(file) as z:
                    data=dict(z)
                np.savez(file,**data,tcp_target=data["tcp"])
            source = [(p/"trial.npz").read_bytes() for p in paths]
            runs = self.batch(paths)
        for i,j in ((0,2),(3,1)):
            r=runs[i]
            self.assertEqual(r.report["background"]["reference"],str(runs[j].path))
            np.testing.assert_allclose(r.data["soft_comp_Fy_N"][:301],
                                       .8*((np.arange(301)>=80)&(np.arange(301)<125)),atol=1e-10)
            np.testing.assert_allclose(r.data["soft_comp_Mz_Nm"][:301],0,atol=1e-10)
            self.assertTrue(np.isnan(r.data["soft_comp_Fx_N"][301:]).all())
            self.assertTrue(np.isnan(r.data["operation_code"][301:]).all())
            self.assertNotIn("operation",runs[j].report)
            self.assertEqual(r.report["operation"]["method"],"direct")
            for k in ("directional_models","software_zero","operation_states"):
                self.assertIn(k,views(r,runs))
                fig=Figure()
                draw(fig,k,r,runs)
                self.assertGreater(len(fig.axes),1)
        with patch("handle_force_charts.save_charts"):
            out=a.export(runs,self.root)
        self.assertTrue((out/"compensation_comparison.csv").exists())
        self.assertTrue((out/"operation_states.csv").exists())
        self.assertTrue((out/"background_02.json").is_file())
        models=[json.loads(p.read_text("utf8")) for p in out.glob("background_*.json")]
        self.assertEqual({m["conditions"]["direction"] for m in models},{"A_to_B","B_to_A"})
        for m in models:
            np.testing.assert_allclose(m["software_wrench"],0,atol=1e-10)
        self.assertEqual(source,[(p/"trial.npz").read_bytes() for p in paths])

    def test_moving_tail_and_missing_tail(self):
        for base in (self.trail("moving",True,moving=True),self.fake("old")):
            load=self.trail("load"+base.name,False)
            r,ref=self.batch([load,base])
            self.assertFalse(ref.report["software_zero"]["available"])
            self.assertIn("comp_Fx_N",r.data)
            self.assertNotIn("soft_comp_Fx_N",r.data)
            self.assertNotIn("operation",r.report)

    def test_no_cross_direction(self):
        r,_=self.batch([self.trail("load",False),self.trail("other",True,"B_to_A")])
        self.assertNotIn("comp_Fx_N",r.data)
        self.assertNotIn("operation",r.report)

    def test_sustained_loads_only(self):
        t=np.arange(300)/50
        w=np.zeros((300,4))
        w[20:55,1]=.7
        w[70:100,2]=.75
        w[140:170,0]=-.5
        w[140:170,3]=-.03
        w[200,0]=.2
        w[200,3]=.012
        code,_=op.classify(t,w)
        self.assertEqual(code[[0,35,85,150,200]].tolist(),[0,2,3,4,0])
        np.testing.assert_array_equal(code,op.classify(t,-w)[0])

    def test_contaminated_tail(self):
        ref=self.batch([self.trail("free",True)])[0]
        ref.data["adaptive_flag"][-4:]=1
        with self.assertRaises(ValueError):
            op.correct(ref)
