"""Clean calibration, model isolation and noisy inference for cycle-based routing."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from scipy.sparse import diags
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from core.model import MoE_BottleneckNet
    from cycle_gate import CleanGate
    from cycle_metric import tail_cost,variants
    from cycle_select import pieces
    from cycle_slope import measure


class CycleMetricTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.random.set_rng_state,torch.random.get_rng_state())
        torch.default_generator.manual_seed(31)
        self.x = torch.linspace(-1.,1.,33)[:,None]
        net = MoE_BottleneckNet(1,1,intrinsic_dim=1,n_experts=2)
        net.autoencoder.encode = lambda x,t:x
        net.autoencoder.decode = lambda h:h.square()
        net.moe.gate = nn.Linear(1,2)
        with torch.no_grad():
            for e,c in zip(net.moe.experts,(-.5,1.)):
                e.decoder[-1].weight.zero_()
                e.decoder[-1].bias.fill_(c)
        self.net = net.eval()
        self.prior = net.moe.gate
        self.models = variants(net,self.x)

    def test_partition_and_overlap_are_checked_separately(self):
        graph = diags([1.,1.],[-1,1],shape=(5,5),format='csr')
        s = torch.tensor([[1.,0.],[1.,0.],[0.,1.],[.9,1.],[0.,1.]])
        self.assertEqual(pieces(graph,s).tolist(),[[1,0],[1,0],[2,1],[1,0]])
        self.assertIsNone(pieces(graph,s.new_tensor([[1.,0.]]*5)))

    @torch.no_grad()
    def test_cycle_derivative_matches_full_forward(self):
        self.check_derivative(self.models)

    def test_tail_penalties(self):
        c = torch.tensor([0.,.1,4.,100.,1.e6],dtype=torch.double)
        for tag in ('logcost','capcost'):
            a,d = torch.func.jvp(lambda q:tail_cost(q,tag),(c,),(torch.ones_like(c),))
            self.assertEqual(a[0],0.)
            self.assertEqual(d[0],1.)
            self.assertTrue((a.diff()>0).all() and (d.diff()<0).all())
            self.assertTrue((a<=c).all())
            if tag=='capcost':
                self.assertLess(a.max(),9.)
        self.check_derivative(variants(self.net,self.x,tails=True))

    @torch.no_grad()
    def check_derivative(self,models):
        x = self.x.double()
        for net in models.values():
            net.double()
        b = torch.ones_like(x)
        for row in measure(models,x,b[:,:,None]):
            net = models[row['tag']]
            def predict(u):
                return net(.99*u,torch.full_like(u,.99))[0]
            _,jac = torch.func.jvp(predict,(x,),(b,))
            self.assertAlmostEqual(row['soft_max'],float((jac-b).abs().max()))
            self.assertAlmostEqual(row['sigma_max'],float(jac.abs().max()))

    @torch.no_grad()
    def test_training_calibration_and_fixed_charts(self):
        self.assertIs(self.models['base'],self.net)
        self.assertIs(self.net.moe.gate,self.prior)
        self.assertEqual(set(self.models),{'base','bounded','metric','margin'})
        h = .99*self.x
        scale = h.std(unbiased=False)
        ref = CleanGate(self.net,scale,'bounded')
        bounded = self.models['bounded']
        torch.testing.assert_close(bounded.moe.gate(h),ref(h))
        for mode in ('bounded','metric','margin'):
            model = self.models[mode]
            gate = model.moe.gate
            self.assertEqual(gate.mode,mode)
            self.assertIsNot(gate.prior,self.prior)
            self.assertIsNot(model.moe.experts,self.net.moe.experts)
            torch.testing.assert_close(gate.prior.state_dict(),self.prior.state_dict())
            torch.testing.assert_close(model.moe.experts.state_dict(),self.net.moe.experts.state_dict())
            torch.testing.assert_close(gate.scale,scale)
            # For this encoder the normalized training cycle error equals dx.
            torch.testing.assert_close(gate.transform,torch.tensor([[1./(1.+1.e-5)]]))

    @torch.no_grad()
    def test_noisy_routes_decode_before_mixing(self):
        x = torch.tensor([[.31],[-.23],[.66],[.81]])
        t = torch.tensor([[.2],[.41],[.72],[.95]])
        h = self.net.autoencoder.encode(x,t)
        f = torch.stack([e(h)[0] for e in self.net.moe.experts],1)
        y = torch.stack([self.net.autoencoder.decode(u) for u in f.unbind(1)],1)
        for mode in ('bounded','metric','margin'):
            model = self.models[mode]
            gate = model.moe.gate
            before = [v.clone() for v in gate.buffers()]
            p = gate.logits(h,t,y).softmax(1)
            pred,w = model(x,t)
            torch.testing.assert_close(w[:,:,0],p)
            torch.testing.assert_close(pred,(p[:,:,None]*y).sum(1))
            legacy = self.net.autoencoder.decode((p[:,:,None]*f).sum(1))
            self.assertGreater(float((pred-legacy).abs().max()),.01)
            pred,w = model(x,t,hard=True)
            top = p.argmax(1)
            torch.testing.assert_close(w[:,:,0],nn.functional.one_hot(top,2).to(x))
            torch.testing.assert_close(pred,y[torch.arange(len(x)),top])
            torch.testing.assert_close(list(gate.buffers()),before,atol=0,rtol=0)


if __name__=='__main__':
    unittest.main()
