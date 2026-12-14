"""Independent checks for the finite training guards on a chart displacement."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import landing_fit as lf
    import landing_study as study
    import landing_shield as shield
    import landing_check as check
    import landing_series as series
    import landing_series_report as series_report
    from report import table
    from spatial_audit import training
    from step_eval import explicit,same_cover
    import test_curvature_step as curves


def matrix(values):
    return torch.tensor(values,dtype=torch.double)


def identity_gate():
    return SimpleNamespace(autoencoder=SimpleNamespace(encode=lambda x,t:x/t),
                           moe=SimpleNamespace(gate=lambda h:h))


class LandingTests(unittest.TestCase):
    def test_all_pairs_across_blocks(self):
        g = torch.Generator().manual_seed(73)
        x,r,d = torch.randn(3,517,2,dtype=torch.double,generator=g)
        x[-1] = x[0]
        # Compare both modes against an independent dense triangular enumeration.
        i,j = torch.triu_indices(len(x),len(x),offset=1)
        dist = lambda v:(v[i]-v[j]).norm(dim=1)
        dx,dr = dist(x),dist(r)
        for move,flag in ((None,dr>=.8*dx),(d,(dr<dx)&(dist(r+d)>=dx))):
            use = (dx>1.e-12)&flag
            self.assertTrue((use&(i<512)&(j>=512)).any())
            torch.testing.assert_close(lf.pairs(x,r,move),torch.stack((i[use],j[use]),1))

    def test_fraction_uses_first_exit_of_originally_passing_rows(self):
        r = matrix([[.6,0.],[0.,0.],[1.2,0.],[1.,0.]])
        d = matrix([[0.,2.],[1.,0.],[4.,0.],[0.,0.]])
        # The first row reaches the unit circle at .4, the second at .6.
        self.assertAlmostEqual(lf.fraction(r,d,matrix([1.,.6,1.,1.])),.995*.4)
        self.assertEqual(lf.fraction(r,-r,1.),1.)
        self.assertEqual(lf.fraction(r[-1:],matrix([[0.,1.]]),1.),0.)

    def test_dual_projection(self):
        B = matrix([[2.,0.],[0.,3.],[0.,0.]])
        U = matrix([[0.,1.],[1.,0.],[1.,0.]])
        step = lf.project(B,U,matrix([1.,6.,8.]))
        torch.testing.assert_close(step,matrix([[0.,.5],[2.,0.]])/1.01)
        # Equally strong opposing halfspaces must cancel.
        opposite = lf.project(B[:1].repeat(2,1),matrix([[1.,0.],[-1.,0.]]),matrix([1.,1.]))
        torch.testing.assert_close(opposite,torch.zeros_like(step))

    @torch.no_grad()
    def test_two_targets_at_one_switch_have_distinct_normals(self):
        net = identity_gate()
        x,y,B = matrix([[0.,0.,0.]]),matrix([[1.,0.,.2]]),matrix([[2.,-1.]])
        blocks,axes,deficit = lf.contact(net,y,B,lf.margins(net,x),10)
        torch.testing.assert_close(blocks,B.repeat(2,1))
        torch.testing.assert_close(axes,matrix([[-1.,1.,0.],[-1.,0.,1.]])/2**.5)
        torch.testing.assert_close(deficit,matrix([.75,.55])/2**.5)

    @torch.no_grad()
    def test_directional_repair_does_not_scale_unrelated_coefficients(self):
        x = matrix([[1.,0.],[1.1,0.]])
        y = matrix([[1.,0.],[1.19,0.]])
        net = identity_gate()
        basis = torch.eye(2,dtype=x.dtype)
        p = matrix([[0.,.02],[.06,.02]])
        rows,count = shield.protect_rows(net,x,y,lf.margins(net,x),basis,1.)
        self.assertEqual(count,1)
        new,steps = shield.repair(rows,p,1.)
        self.assertGreater(steps,0)
        self.assertEqual(len(lf.pairs(x,y-x,new)),0)
        torch.testing.assert_close(new[:,1],p[:,1])
        torch.testing.assert_close(new.mean(0),p.mean(0))

    @torch.no_grad()
    def test_paired_directions_and_counts(self):
        case = curves.CurvatureTests()
        case.setUp()
        ref,x = case.ref,case.x
        models,_ = lf.compare(ref,x,[x[None]],x,solver=shield.fit_chart,tags=shield.TAGS)
        groups = list(check.locations(ref,x[None]))
        self.assertEqual([i[0] for i in groups],['shared','tie'])
        for name,obs,src,dst in groups:
            self.assertTrue((src!=dst).all())
            if name=='tie':
                self.assertEqual(len(obs),2)
                torch.testing.assert_close(src.flip(0),dst)
            audit = list(check.measure(models,obs,src,dst,1.))
            for r in audit:
                for part in ('source','target','joint','accurate','all'):
                    self.assertEqual(r[part+'_fail'],audit[0][part+'_fail']
                                     +r[part+'_lost']-r[part+'_rescued'])
                if r['tag'] in ('ray','shield','push_ray','push'):
                    self.assertEqual(r['joint_lost'],0)

    @torch.no_grad()
    def test_empty_series_chart_keeps_decoder_and_has_no_fit_record(self):
        case = curves.CurvatureTests()
        case.setUp()
        ref,x = case.ref,case.x
        ref.moe.gate.gate.bias[0] = -5.
        models,log = series.compare(ref,x)
        self.assertEqual(len(log),2)
        for tag in ('shield','push'):
            model = models[tag]
            h = lf.encode(ref,x)
            def output(m):
                return m.autoencoder.decode(m.moe.experts[0](h)[0])
            torch.testing.assert_close(output(ref),output(model))
            explicit(model,x,.65)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'fit.csv'
            sites = {'0':0,'1':len(x)}
            table(path,log)
            batch = series_report.fits(path,sites)
            self.assertEqual({r['expert'] for r in batch},{'1'})
            self.assertTrue(all(int(r['pairs'])==len(x)*(len(x)-1)//2 for r in batch))
            table(path,log+[log[0]])
            with self.assertRaises(ValueError):
                series_report.fits(path,sites)
            table(path,[dict(log[0],rescued=1),log[1]])
            with self.assertRaises(ValueError):
                series_report.fits(path,sites)

    def test_protection_limits_a_whole_chart(self):
        class Move:
            def __init__(self,offset,slope):
                self.offset,self.coeff = offset,slope
            def __call__(self,y):
                return (y-self.offset)*self.coeff

        net = identity_gate()
        x,y = matrix([[0.,0.],[.1,0.]]),matrix([[.25,0.],[.3,0.]])
        # Increasing the residual difference from .05 to .25 hits .1 at t=.25.
        layer = Move(matrix([.25,0.]),matrix([-4.,0.]))
        safe,n,a = lf.protected(net,x,y,lf.margins(net,x),layer,1.)
        self.assertEqual(n,1)
        self.assertAlmostEqual(a,.995*.25)
        torch.testing.assert_close(safe(y),a*layer(y))
        self.assertEqual(len(lf.pairs(x,y-x,safe(y))),0)
        # Although the full step reduces MSE, it would lose the second chart.
        x,y = matrix([[.3,0.]]),matrix([[.1,.3]])
        layer = Move(matrix([-.4,.6]),matrix([1.,1.]))
        safe,n,a = lf.protected(net,x,y,lf.margins(net,x),layer,1.)
        self.assertEqual((n,a),(0,.5))
        self.assertTrue((lf.margins(net,y+safe(y))>0).all())

    @torch.no_grad()
    def test_real_switch_and_frozen_cache(self):
        case = curves.CurvatureTests()
        case.setUp()
        ref,x = case.ref,case.x
        tracks = [x[None]]
        cfg = SimpleNamespace(tag='fit',check='training',weights=None)
        with tempfile.TemporaryDirectory() as folder,patch.object(study,'OUT',Path(folder)):
            with patch.object(study.scale_data,'training',return_value=tracks):
                fitted,log = study.tracks(cfg,dict(base=ref),x)
            cfg.weights = 'fit_weights'
            models,_ = study.tracks(cfg,dict(base=ref),x)
            with self.assertRaises(ValueError):
                study.tracks(cfg,dict(base=ref),x.flip(0))
        self.assertEqual(tuple(models),('base',*lf.TAGS))
        same_cover(models,x,.65)
        for tag,model in models.items():
            explicit(model,x,.65)
            t = x.new_full((len(x),1),.99)
            torch.testing.assert_close(model(t*x,t),fitted[tag](t*x,t))
        for row in log:
            self.assertEqual(row['ties'],1)
            if row['tag']=='safe':
                self.assertEqual(row['lost']+row['tie_lost']+row['own_lost'],0)
                self.assertLessEqual(row['mse'],row['old_mse']+1.e-12)
        audit = list(training(models,tracks,x))
        safe = [r for r in audit if r['tag']=='safe']
        self.assertEqual(len(safe),2)
        for r in safe:
            self.assertEqual(r['added_errors']+r['added_bad'],0)


if __name__=='__main__':
    unittest.main()
