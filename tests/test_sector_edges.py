"""Signed chord margins, chart masks and fixed-storage remine tests."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from sector_edges import EdgeGuard, signed_gap


def fixture(d=2):
    net = nn.Module()
    net.moe = nn.Module()
    net.moe.experts = nn.ModuleList([nn.Module(),nn.Module()])
    for m in net.moe.experts:
        m.encoder = nn.Sequential(nn.Linear(3,3),nn.Identity(),nn.Linear(3,d))
        for layer in (m.encoder[0],m.encoder[2]):
            nn.init.eye_(layer.weight)
            nn.init.zeros_(layer.bias)
    x = torch.tensor([[-1.,0.,-1.],[1.,0.,-1.],[0.,-.5,1.],[0.,.5,1.]])
    return net.eval(),x,torch.arange(4),torch.zeros(4,dtype=torch.long)


class TestSectorEdges(unittest.TestCase):
    def test_signed_gap_agrees_with_geometry_and_is_rigid_invariant(self):
        p = torch.tensor([[[-1.,0.],[1.,0.],[0.,-.5],[0.,.5]],
                          [[-1.,0.],[1.,0.],[-1.,2.],[1.,2.]],
                          [[-1.,0.],[1.,0.],[4.,4.],[5.,4.]],
                          [[0.,0.],[0.,0.],[0.,0.],[0.,0.]]])
        expected = torch.tensor([-.5,2.,5.,0.])
        torch.testing.assert_close(signed_gap(p),expected)
        rot = torch.tensor([[.6,-.8],[.8,.6]])
        torch.testing.assert_close(signed_gap(p.flip(1)@rot+2),expected)
        x = p[:1].requires_grad_(True)
        (-signed_gap(x)).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(float(signed_gap(x-.05*x.grad)),float(signed_gap(x)))

    def test_intervals(self):
        p = torch.tensor([[0.,2.,1.,4.],[2.,0.,4.,5.],[1.,1.,1.,1.]])
        torch.testing.assert_close(signed_gap(p.unsqueeze(2)),torch.tensor([-1.,2.,0.]))

    def test_mining_preserves_model_rng_and_buffers(self):
        net,x,idx,k = fixture()
        before = {n:t.clone() for n,t in net.state_dict().items()}
        state = torch.random.get_rng_state()
        guard = EdgeGuard(net,x,x,idx,k,1.,11)
        self.assertEqual(guard.history[0]['violated'],1)
        self.assertEqual(guard.history[0]['pool'],1)
        self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
        for name,p in net.state_dict().items():
            torch.testing.assert_close(p,before[name])
        ptr = [t.data_ptr() for t in (guard.ids,guard.weights)]
        self.assertTrue((guard.ids[:,:4].sort(1).values==idx).all())
        loss = guard.loss(net,x,idx.repeat(32))
        self.assertGreater(loss.item(),0.)
        loss.backward()
        self.assertGreater(net.moe.experts[0].encoder[2].weight.grad.norm().item(),0.)
        with torch.no_grad():
            net.moe.experts[0].encoder[2].weight[1,2] = 1.
        guard.refresh(.5)
        self.assertEqual(guard.history[-1]['violated'],0)
        self.assertEqual(guard.loss(net,x,idx).item(),0.)
        self.assertEqual(ptr,[t.data_ptr() for t in (guard.ids,guard.weights)])
        self.assertTrue(torch.equal(state,torch.random.get_rng_state()))

    def test_exclude_observation_intersections(self):
        net,x,idx,k = fixture()
        x[:,2] = 0.
        guard = EdgeGuard(net,x,x,idx,k,1.,11)
        # Of three disjoint endpoint pairings, only the two noncrossing
        # pairs should remain after screening in observation space.
        self.assertEqual(guard.history[-1]['pairs'],2)
        self.assertFalse((guard.ids[:,:2]==idx[:2]).all(1).any())

    def test_no_candidates(self):
        for d in (1,2):
            net,x,idx,k = fixture(d)
            for obs,chart in ((x,idx//2),(torch.zeros_like(x),k)):
                guard = EdgeGuard(net,obs,obs,idx,chart,1.,11)
                self.assertEqual(guard.history[-1]['pairs'],0)
                loss = guard.loss(net,obs,idx)
                self.assertEqual(loss.item(),0.)
                loss.backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))


if __name__=='__main__':
    unittest.main()
