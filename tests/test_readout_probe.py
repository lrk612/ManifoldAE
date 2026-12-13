"""Independent checks of cached readout probes and training-pair corrections."""
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import readout_eval
    import readout_pool
    from readout_probe import extremes,measure
    from core.model import MoE_BottleneckNet
    from pilot import smooth


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.random.set_rng_state,torch.random.get_rng_state())
        torch.default_generator.manual_seed(37)

    def test_singular_extremes(self):
        a = torch.randn(7,2,5,dtype=torch.double)
        a[0].zero_()
        a[1,1] = a[1,0]
        for d in (1,2):
            lo,hi = extremes(a[:,:d])
            values = torch.linalg.svdvals(a[:,:d])
            torch.testing.assert_close(lo,values[:,-1])
            torch.testing.assert_close(hi,values[:,0])
        with self.assertRaises(ValueError):
            extremes(a.transpose(1,2))

    @torch.no_grad()
    def test_cached_directions_and_sampling(self):
        net = smooth(MoE_BottleneckNet(4,6,intrinsic_dim=2,n_experts=2),6.).double().eval()
        other = copy.deepcopy(net)
        other.autoencoder.decoder[-1].weight.mul_(40.)
        other.autoencoder.decoder[-1].bias.add_(1.)
        models = dict(base=net,changed=other)
        x = torch.randn(12,4,dtype=torch.double)
        b = torch.linalg.qr(torch.randn(12,4,2,dtype=x.dtype)).Q
        t = x.new_full((len(x),1),.99)
        rows = list(measure(models,x,b))
        self.assertEqual([r['tag'] for r in rows],list(models))
        for row in rows:
            model = models[row['tag']]
            def predict(q):
                return model(t*q,t)[0]
            cols = [torch.func.jvp(predict,(x,),(v,))[1] for v in b.unbind(-1)]
            jac = torch.stack(cols,-1)
            s = torch.linalg.svdvals(jac)
            error = torch.linalg.svdvals(jac-b)[:,0]
            self.assertAlmostEqual(row['sigma_min'],float(s.min()))
            self.assertAlmostEqual(row['sigma_max'],float(s.max()))
            self.assertAlmostEqual(row['soft_max'],float(error.max()))
            self.assertEqual(row['soft_bad'],int((error>=1).sum()))
            self.assertLess(row['jvp_check'],1.e-10)
        tracks = x.reshape(3,4,4)
        self.assertLess(max(readout_eval.agreement(models,tracks,.8).values()),1.e-10)

        # Mixing features before decoding must fail even with the correct gate.
        def legacy(model,q,t,ts):
            base = model.autoencoder
            f,p = model.moe.expert_outputs(base.encode(q,t))
            return base.decode((p[:,:,None]*f).sum(1)),p
        with patch.object(readout_eval,'sampling_prediction',legacy),self.assertRaises(ArithmeticError):
            readout_eval.agreement(models,tracks,.8)
        other.moe.experts[0].encoder[-1].bias.add_(1.)
        with self.assertRaises(ValueError):
            readout_eval.agreement(models,tracks,.8)

    def test_duplicate_sites_partial_violations_and_softening(self):
        x = torch.tensor([0.,0.,1.,10.,20.],dtype=torch.double)
        # Expert 0 has three violating sites. Expert 1 only covers the
        # endpoints with ratio .98, inside the soft margin but below one.
        scores = torch.stack((0*x,-((x>0)&(x<20)).double()),1)
        y = torch.stack((x+1.2*(x==1).double(),1.98*x),1)
        a = torch.stack((y,torch.ones_like(y)),2)
        w = x.new_tensor([[1.],[0.]])
        with patch.object(readout_pool,'maps',return_value=(a,scores)):
            f,target,bad,peak = readout_pool.active_pairs(None,x[:,None],w)
        self.assertEqual((bad,len(f)),(3,6))
        self.assertAlmostEqual(peak,1.2)
        torch.testing.assert_close(f[:,1],torch.zeros_like(f[:,1]))
        def excess(u):
            return ((f@u-target).norm(dim=1)-.9).clamp_min(0).square().mean()
        inv = torch.eye(2,dtype=x.dtype)
        adjusted = readout_pool.soften(f,target,w,inv,10.)
        self.assertLess(float(excess(adjusted)),float(excess(w)))
        torch.testing.assert_close(readout_pool.soften(f[:0],target[:0],w,inv,10.),w)


if __name__=='__main__':
    unittest.main()
