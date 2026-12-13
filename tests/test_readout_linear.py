"""Check affine readout rows against decoded branches and production Soft."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from readout_linear import fit_system,frame,linearize,maps,matrices
    from core.model import MoE_BottleneckNet
    from pilot import smooth


class ReadoutTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.random.set_rng_state,torch.random.get_rng_state())
        torch.default_generator.manual_seed(41)

    @torch.no_grad()
    def test_affine_rows_and_soft_product_rule(self):
        net = smooth(MoE_BottleneckNet(4,6,intrinsic_dim=2,n_experts=3),6.).double().eval()
        x = torch.randn(9,4,dtype=torch.double)
        v = torch.randn_like(x)
        t = x.new_full((len(x),1),.99)
        a,g = maps(net,x)
        da,frozen,full = linearize(net,x,v)
        torch.testing.assert_close(a[...,-1],torch.ones_like(g))
        for derivative in (da,frozen,full):
            self.assertLess(float(derivative[...,-1].abs().max()),1.e-14)

        # Use the cached rows with a different final layer, including the intercept.
        base = net.autoencoder
        layer = base.decoder[-1]
        layer.weight.normal_()
        layer.bias.copy_(x.new_tensor([1.,-2.,3.,-4.]))
        w = torch.cat([layer.weight.T,layer.bias[None]])
        def predict(q):
            h = base.encode(t*q,t)
            y = torch.stack([base.decode(e(h)[0]) for e in net.moe.experts],1)
            mixed,p = net(t*q,t)
            return y,mixed,p

        (y,mix,p),(dy,dmix,dp) = torch.func.jvp(predict,(x,),(v,))
        torch.testing.assert_close(a@w,y)
        torch.testing.assert_close(g.softmax(1),p[:,:,0])
        torch.testing.assert_close((p*a).sum(1)@w,mix)
        torch.testing.assert_close(da@w,dy)
        torch.testing.assert_close(frozen@w,(p*dy).sum(1))
        torch.testing.assert_close((full-frozen)@w,(dp*y).sum(1))
        torch.testing.assert_close(full@w,dmix)
        self.assertGreater(float((dmix-frozen@w).norm()),1.e-5)

    def test_global_plane_with_linear_neighborhoods(self):
        # Each row of the cloud has 39 closer neighbors on its own line.
        t = torch.linspace(-1,1,40,dtype=torch.double)
        x = torch.stack((t.repeat(2),torch.cat((0*t,0*t+10)),0*t.repeat(2)),1)
        span,local,keep = frame(x,2)
        self.assertEqual(span.shape,(2,3))
        self.assertTrue(keep[:,0].all())
        self.assertFalse(keep[:,1].any())
        torch.testing.assert_close((local@span)[keep].abs(),x.new_tensor([1.,0.,0.]).expand_as(x))
        with self.assertRaises(ValueError):
            frame(x[:40],2)
        model = smooth(MoE_BottleneckNet(3,6,intrinsic_dim=2,n_experts=2),6.).double().eval()
        m = matrices(model,x,2)
        self.assertEqual(len(m['branch'][0]),len(m['point'][0]))
        for mode in ('frozen','full'):
            torch.testing.assert_close(m[mode][1],(local@span)[keep])

    def test_solve_matches_stacked_least_squares(self):
        def rand(n,p):
            return torch.randn(n,p,dtype=torch.double)
        w,noise = rand(5,3),rand(8,5)
        m = {key:(rand(i,5),rand(i,3)) for i,key in enumerate(
             ('point','edge','soft','branch','frozen','full'),4)}
        radius = 16.
        for mode in ('value','branch','frozen','full'):
            with self.subTest(mode=mode):
                rows = [(*m['point'],1.),(*m['edge'],.15),(*m['soft'],.5),
                        (noise,noise@w,.5)]
                if mode!='value':
                    rows.append((*m['branch'],.16))
                if mode in ('frozen','full'):
                    rows.append((*m[mode],.16))
                # Both noise and ridge penalize movement away from the initial readout.
                eye = torch.eye(len(w),dtype=w.dtype)
                rows.append((eye,w,5.e-5*len(w)))
                a,b = [torch.cat([r[j]*(r[2]/len(r[0]))**.5 for r in rows]) for j in (0,1)]
                fit,inv = fit_system(m,w,noise,radius,mode)
                torch.testing.assert_close(torch.from_numpy(fit),torch.linalg.lstsq(a,b).solution)
                torch.testing.assert_close(torch.from_numpy(inv)@(a.T@a),eye)


if __name__=='__main__':
    unittest.main()
