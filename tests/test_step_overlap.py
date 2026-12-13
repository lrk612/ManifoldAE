"""Coordinate changes, missing triples and local damping at fixed decoder weights."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from pilot import smooth,MoE_BottleneckNet
    from chart_step import Updated
    from step_overlap import overlap
    from step_probe import distinct
    from verify import evaluate


class OverlapTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.random.set_rng_state,torch.random.get_rng_state())
        torch.default_generator.manual_seed(510)

    def affine(self,experts):
        net = MoE_BottleneckNet(2,2,intrinsic_dim=2,n_experts=experts).double()
        net.autoencoder.encode = lambda x,t:x/t
        net.autoencoder.decode = lambda h:h
        net.moe.gate.expert_embeddings.data.zero_()
        for i,e in enumerate(net.moe.experts):
            e.encoder = nn.Linear(2,2,bias=False).double()
            e.decoder = nn.Linear(2,2,bias=False).double()
            w = torch.tensor([[0.,-1.-i],[1.,i/2]],dtype=torch.double)
            e.encoder.weight.data.copy_(w)
            e.decoder.weight.data.copy_(torch.linalg.inv(w))
        return net

    @torch.no_grad()
    def test_triple_derivative_counts_and_defect(self):
        net = self.affine(3)
        x = torch.randn(30,2,dtype=torch.double)
        for a in (1.,1.1):
            net.moe.experts[1].decoder.weight.mul_(a)
            stats = overlap(net,x)
            self.assertEqual(stats['ordered_pairs'],180)
            self.assertEqual(stats['ordered_triples'],180)
            self.assertEqual(stats['outside'],0)
            self.assertEqual(stats['singular'],0)
            self.assertAlmostEqual(stats['triple_c1_max'],a-1.)
            self.assertAlmostEqual(stats['roundtrip_max'],a-1.)
            check = evaluate(net,x)
            self.assertEqual(check['triple_points'],30)
            self.assertEqual(check['triple_groups'],1)
            self.assertAlmostEqual(check['max_secant'],a-1.)

    def test_missing_triples_are_not_zero(self):
        net = self.affine(2)
        stats = overlap(net,torch.randn(15,2,dtype=torch.double))
        self.assertEqual(stats['ordered_pairs'],30)
        self.assertEqual(stats['ordered_triples'],0)
        self.assertIsNone(stats['triple_c1_max'])

    @torch.no_grad()
    def test_adaptive_steps_remain_on_the_same_intrinsic_line(self):
        import copy
        x = torch.randn(41,7)
        net = Updated(smooth(MoE_BottleneckNet(7,8,intrinsic_dim=2,n_experts=2),5.),x)
        t = x.new_full((len(x),1),.99)
        h = net.autoencoder.encode(.99*x,t)
        models = dict(base=net)
        z,u = net.moe.experts[0].encoder.proposal(h,t)
        for policy in ('before','after'):
            model = copy.deepcopy(net)
            models[policy] = model
            for e in model.moe.experts:
                e.encoder.policy = policy
            v,dv = model.moe.experts[0].encoder.proposal(h,t)
            torch.testing.assert_close(z,v)
            self.assertTrue((dv.norm(dim=1)<=u.norm(dim=1)).all())
            self.assertTrue(((dv*u).sum(1)>0).all())
            torch.testing.assert_close(dv[:,0]*u[:,1],dv[:,1]*u[:,0],atol=1.e-6,rtol=1.e-5)
        self.assertTrue(all(k==src for k,_,src in distinct(models)))


if __name__=='__main__':
    unittest.main()
