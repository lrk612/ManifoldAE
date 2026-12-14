"""Synthetic training trajectories and deterministic auxiliary losses."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from corridor_audit import track_ids
    from corridor_fit import Extra,neighbors,temporal,upper_loss


class CorridorFitTests(unittest.TestCase):
    def test_track_endpoints_use_one_sided_neighbors(self):
        runs = [torch.zeros(2,3,1),torch.zeros(1,2,1)]
        self.assertEqual(temporal(runs).tolist(),
                         [[1,1],[0,2],[1,1],[4,4],[3,5],[4,4],[7,7],[6,6]])
        with self.assertRaises(ValueError):
            temporal([runs[0],torch.zeros(2,1,3)])

    def test_cross_track_and_transverse_neighbors(self):
        # A horizontal trajectory. The closest other-track point is parallel,
        # the most transverse point is farther away and directly above.
        runs = [torch.tensor([[[0.,0.],[.1,0.],[.3,0.]]]),
                torch.tensor([[[.5,0.],[0.,1.],[.2,1.2],[1.5,.1],[2.,.3]]])]
        x = torch.cat([r[0] for r in runs])
        ids,along = track_ids(runs),temporal(runs)
        result = neighbors(x,ids,along,k=2,block=2)
        self.assertEqual(result['near'][0].tolist(),[1,2])
        self.assertEqual(result['across'][0].tolist(),[3,4])
        self.assertEqual(result['span'][0].tolist(),[4])
        self.assertTrue((ids[result['across']]!=ids[:,None]).all())
        # Reversing the tangent at interior points should preserve the ranking.
        reverse = neighbors(x,ids,along.flip(1),k=2,block=len(x))
        for key in result:
            self.assertTrue(torch.equal(result[key],reverse[key]))

    def test_ignore_duplicates_and_reject_missing_cross_track_choices(self):
        x = torch.tensor([[0.],[1.],[2.],[0.],[3.],[4.]])
        runs = [x.view(2,3,1)]
        along,ids = temporal(runs),track_ids(runs)
        links = neighbors(x,ids,along,k=2)
        self.assertEqual(links['near'][0].tolist(),[1,2])
        self.assertEqual(links['across'][0].tolist(),[4,5])
        with self.assertRaisesRegex(ValueError,'Not enough'):
            neighbors(x,ids,along,k=3)
        with self.assertRaises(ValueError):
            neighbors(x,ids,along,k=1)
        with self.assertRaises(ValueError):
            neighbors(x*torch.nan,ids,along,k=2)

    def test_confidence_penalty_only_above_correct_margin(self):
        scores = torch.tensor([[1.,6.,2.],[4.,0.,2.],[2.,1.,3.]],requires_grad=True)
        loss = upper_loss(scores,torch.tensor([1,0,1]))
        factor = .05**3/3
        self.assertAlmostEqual(loss.item(),4*factor)
        loss.backward()
        expected = torch.zeros_like(scores)
        expected[0] = torch.tensor([0.,4.,-4.])*factor
        torch.testing.assert_close(scores.grad,expected)


class CorridorExtraTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([[1.],[-2.],[3.],[-4.]])
        self.index = {'span':torch.tensor([[1,3],[0,2],[1,3],[0,2]])}
        self.scores = torch.tensor([[5.,1.],[0.,1.]],requires_grad=True)
        self.labels = torch.tensor([0,1])

    def extra(self,mode,seed=7):
        cfg = SimpleNamespace(seed=seed,steps=3,batch=2)
        return Extra(mode,self.x,self.x,self.index,2.,cfg)

    def test_independent_tape_replays_across_modes(self):
        state = torch.random.get_rng_state()
        first = self.extra('span')
        same = self.extra('pool')
        other = self.extra('span',seed=8)
        self.assertTrue(torch.equal(torch.random.get_rng_state(),state))
        self.assertTrue(torch.equal(first.tape,same.tape))
        self.assertFalse(torch.equal(first.tape,other.tape))
        net = self.network()
        replay = self.extra('span')
        for step in range(1,4):
            a,b = [o(net,self.scores,self.labels) for o in (first,replay)]
            self.assertEqual(a.item(),b.item())
            self.assertEqual(first.step.item(),step)

    @staticmethod
    def network():
        # Positive anchors choose 2x, negative anchors choose 3x.
        def block(scale):
            layer = nn.Sequential(nn.Linear(1,1),nn.Identity(),nn.Linear(1,1))
            for i in (0,2):
                layer[i].weight.fill_(scale if i==0 else 1.)
                layer[i].bias.zero_()
            return layer
        with torch.random.fork_rng(devices=[]),torch.no_grad():
            gate = nn.Linear(1,2,bias=False)
            gate.weight.copy_(torch.tensor([[1.],[-1.]]))
            group = [SimpleNamespace(encoder=block(m),decoder=block(1.)) for m in (2.,3.)]
        return SimpleNamespace(moe=SimpleNamespace(gate=gate,n_experts=2,experts=group),
                               autoencoder=SimpleNamespace(decode=nn.Identity()))

    def test_span_trains_anchor_expert_on_both_ends(self):
        net = self.network()
        extra = self.extra('span')
        # Anchors 0 and 2, opposite-sign neighbors 1 and 3. For the selected
        # expert the residual is x, so the squared secant ratio is exactly 1.
        extra.tape[0] = torch.tensor([0,17])
        loss = extra(net,self.scores,self.labels)
        expected = 2.**2*(1+4+9+16)/4+.05**2
        self.assertAlmostEqual(loss.item(),expected,places=5)
        loss.backward()
        self.assertIsNone(self.scores.grad)
        self.assertIsNone(net.moe.gate.weight.grad)
        a,b = net.moe.experts
        self.assertAlmostEqual(a.encoder[0].weight.grad.item(),2*expected,places=5)
        self.assertEqual(b.encoder[0].weight.grad.item(),0.)

    def test_pool_reconstructs_anchors_without_chord_penalty(self):
        net = self.network()
        extra = self.extra('pool')
        extra.tape[0] = torch.tensor([0,8])
        loss = extra(net,self.scores,self.labels)
        self.assertEqual(loss.item(),2.**2*(1+16)/2)
        loss.backward()
        self.assertIsNone(net.moe.gate.weight.grad)
        for expert in net.moe.experts:
            self.assertGreater(expert.decoder[2].weight.grad.abs().item(),0.)

    def test_limited_adds_cap_gradient_to_span(self):
        net = self.network()
        cap,span,limited = [self.extra(mode) for mode in ('cap','span','limited')]
        penalty = cap(net,self.scores,self.labels)
        self.assertEqual(cap.step.item(),0)
        loss = limited(net,self.scores,self.labels)
        torch.testing.assert_close(loss,span(net,self.scores,self.labels)+penalty)
        expected, = torch.autograd.grad(penalty,self.scores)
        loss.backward()
        self.assertGreater(expected.abs().sum().item(),0.)
        torch.testing.assert_close(self.scores.grad,expected)
        self.assertIsNone(net.moe.gate.weight.grad)


if __name__=='__main__':
    unittest.main()
