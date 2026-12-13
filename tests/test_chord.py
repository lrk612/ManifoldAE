"""Check train-only chord selection, worst-direction updates and derivatives."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1] / 'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from chord import ChordBank, chords
    from chord_check import bursts
    from chord_project import adjust
    from burst_profile import neighbours
    from core.model import ExpertAE


def setup(x,gate):
    # All observations belong to both charts. The gate may reject interior probes.
    ids = torch.arange(len(x))
    dist = torch.cdist(x,x).fill_diagonal_(float('inf'))
    region = SimpleNamespace(near=dist,blocks=[(k,ids,dist) for k in range(2)])
    with torch.random.fork_rng(devices=[]):
        pair = [ExpertAE(2,2).double() for _ in range(2)]
        decoder = nn.Linear(2,2).double()
    for m in pair:
        m.encoder[1] = nn.Identity()
        m.decoder[1] = nn.Identity()
    for m in [decoder]+[p for e in pair for p in e.modules() if isinstance(p,nn.Linear)]:
        nn.init.eye_(m.weight)
        nn.init.zeros_(m.bias)
    base = SimpleNamespace(encode=lambda y,t:y/t,decode=decoder)
    moe = SimpleNamespace(n_experts=2,experts=pair,gate=gate)
    return SimpleNamespace(autoencoder=base,moe=moe),region


class ChordTests(unittest.TestCase):
    def test_projection_and_filters(self):
        # One interior foot, two endpoints, exterior, thin, tiny and duplicate edge.
        x = torch.tensor([[1,1],[0,0],[4,0],[-1,2],[1,.01],[.00001,.00001],[2,1]],
                         dtype=torch.double)
        near = torch.tensor([[1,2]]*6+[[1,1]])
        a,b,foot,mid = chords(x,near,1.)
        self.assertEqual((a.tolist(),b.tolist()),([0],[0]))
        torch.testing.assert_close(foot,x.new_tensor([[1,0]]))
        torch.testing.assert_close(mid,x.new_tensor([[2,0]]))

    def test_common_candidates_at_boundary(self):
        x = torch.tensor([[1,2],[0,0],[4,0]],dtype=torch.double)
        def gate(h):
            # Reject the first foot and the second midpoint in chart zero only.
            gap = (torch.cdist(h,x.new_tensor([[1,0],[2.5,1]])).amin(1)<.1)*.5
            return torch.stack([-gap,torch.zeros_like(gap)],1)
        net,region = setup(x,gate)
        for mode in ('foot','midpoint'):
            bank = ChordBank(net,x,x,region,mode,8)
            self.assertEqual(list(zip(bank.k.tolist(),bank.i.tolist())),[(0,2),(1,0),(1,1),(1,2)])
            torch.testing.assert_close(bank.h,bank.x)
            self.assertAlmostEqual(float(bank.loss(net,x,x)),0.)

    def test_worst_direction_refresh_and_gradients(self):
        x = torch.tensor([[0,0],[-1,1],[2,1],[1,-2]],dtype=torch.double)
        net,region = setup(x,lambda h:h.new_zeros((len(h),2)))
        decoder = net.autoencoder.decode
        with torch.no_grad():
            decoder.weight[1,1] = 3.
            net.moe.experts[1].decoder[2].weight.mul_(1.1)
        bank = ChordBank(net,x,x,region,'foot',32)
        def first():
            s = bank.active
            return bank.x[s[(bank.i[s]==0)&(bank.k[s]==0)]]
        torch.testing.assert_close(first(),x.new_tensor([[0,1]]))
        with torch.no_grad():
            decoder.weight.copy_(x.new_tensor([[3,0],[0,1]]))
        bank.active.copy_(bank.worst(net,x,x))
        self.assertFalse(torch.allclose(first(),x.new_tensor([[0,1]])))
        # Compare the vectorized top directions and gradients with a direct loop.
        scores = []
        for k,branch in enumerate(net.moe.experts):
            for i in range(len(x)):
                p = bank.x[(bank.i==i)&(bank.k==k)]
                if not len(p):
                    continue
                delta = decoder(branch(p)[0])-decoder(branch(x[i])[0])
                scores.append(((delta-(p-x[i])).square().sum(1)/(p-x[i]).square().sum(1)).max())
        expected = torch.stack(scores)
        self.assertEqual(len(expected),len(bank.active))
        reference = .05**2*torch.relu(expected-.90**2).square().mean()
        actual = bank.loss(net,x,x)
        self.assertGreater(actual.item(),0.)
        torch.testing.assert_close(actual,reference)
        params = [decoder.weight]+[e.decoder[2].weight for e in net.moe.experts]
        for a,b in zip(torch.autograd.grad(actual,params),torch.autograd.grad(reference,params)):
            torch.testing.assert_close(a,b)
        bank.count = 3
        bank.active = bank.worst(net,x,x)
        self.assertEqual(len(bank.active),3)
        top = torch.topk(expected,3).values
        torch.testing.assert_close(bank.loss(net,x,x),.05**2*torch.relu(top-.90**2).square().mean())


class ProjectionTests(unittest.TestCase):
    def trial(self,d,feature=1.):
        # Two perfectly reconstructed observations. The probe prefers a negative slope.
        h = np.array([[-1.],[1.]])
        blocks = [(h,d*h,np.array([0]),np.array([1]),np.array([2*d]))]
        w = np.array([[d]])
        out,info = adjust(blocks,np.eye(1),w,1.,(np.full_like(w,feature),-np.ones_like(w)))
        self.assertEqual(w.item(),d)
        self.assertEqual(info['remaining'],0)
        self.assertLessEqual(info['drift'],.005)
        return out.item(),info

    def test_full_step_restores_observed_secant(self):
        # The trial slope -.001 passes the point tolerance but reverses the pair.
        slope,info = self.trial(.005)
        self.assertEqual((info['fraction'],info['active']),(1.,1))
        self.assertAlmostEqual(abs(slope-.005)/.005,.999)
        self.assertGreater(slope,0.)
        self.assertLess(info['final'],info['peak'])

    def test_backtrack_and_fallback(self):
        slope,info = self.trial(.01)
        self.assertEqual(info['fraction'],.5)
        self.assertAlmostEqual(slope,.0045)
        slope,info = self.trial(.25)
        self.assertEqual((slope,info['fraction']),(.25,0.))

    def test_zero_feature_probe_stays_unresolved(self):
        slope,info = self.trial(.25,feature=0.)
        self.assertEqual(slope,.25)
        self.assertEqual((info['before'],info['after']),(1,1))

    def test_burst_pair_incidence(self):
        # At rho=1 the train/test pair 0-1 contributes once, the test pair 1-2 twice.
        points = torch.tensor([[0.],[1.],[2.],[10.]])
        residual = torch.tensor([[0.],[1.],[0.],[0.]])
        for block in (1,3):
            hits = neighbours(points,residual,cut=1,block=block)
            self.assertEqual(hits.tolist(),[[1,1],[0,1],[0,0]])

    def test_bursts_require_complete_integration(self):
        runs = np.arange(6*21*2).reshape(6,21,2)
        mat = dict(udata=runs.reshape(-1,2).T,t=np.tile(np.arange(21)*.05,6))
        with patch('chord_check.loadmat',return_value=mat):
            # Starts 6 and 9 fit. Start 12 ends at the excluded index 42.
            actual = bursts(Path('.'),(6,42),.05)
            torch.testing.assert_close(actual,torch.tensor(runs[2:4],dtype=torch.float32))
            with self.assertRaisesRegex(ValueError,'No complete test bursts'):
                bursts(Path('.'),(6,36),.05)
            with self.assertRaisesRegex(ValueError,'time grid'):
                bursts(Path('.'),(6,42),.04)
