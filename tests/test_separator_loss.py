"""Prospective filtering, observed secants, and training gradient checks."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from separator_geom import neighbors,geometry
    from separator_rank import broaden,contains,keys,statistics
    from separator_loss import relative,signed,Separation,MODES


class CandidateTests(unittest.TestCase):
    def test_cross_track_and_no_reversed_duplicate(self):
        x = torch.tensor([[0.],[.01],[1.],[1.1],[2.]])
        track = torch.tensor([1,1,2,2,3])
        p = neighbors(x,track,width=1,block=2)
        self.assertEqual(p.tolist(),[[0,2],[1,2],[3,4]])
        torch.testing.assert_close(p,neighbors(x,track,1,5))
        self.assertEqual(neighbors(x,track*0,2).shape,(0,2))

    def test_reject_midpoint_crossing_and_vanishing_gap(self):
        s = torch.tensor([[[0.,y],[.5,w],[1.,y]] for y,w in
                          [(0.,0.),(1.,1.),(1.,-.1),(1.e-6,1.e-6)]])
        p,n,d = geometry(s,torch.tensor([[0,1],[0,2],[0,3]]),1.)
        self.assertEqual(p.tolist(),[[0,1]])
        torch.testing.assert_close(n,torch.tensor([[0.,1.]]))
        torch.testing.assert_close(d,torch.ones(1))

    def test_full_frame_indices_avoid_neighboring_track_leak(self):
        # Track 1 ends at frame 2, so no edge begins there. Frame 3 is not a neighbor of 1.
        pair = torch.tensor([[1,7]])
        mask = broaden(torch.tensor([2]),pair,10)
        test = keys(torch.tensor([2,2,2,1]),torch.tensor([[1,7],[6,0],[3,7],[1,7]]),10)
        self.assertEqual(contains(mask,test).tolist(),[True,True,False,False])
        self.assertFalse(contains(mask[:0],test).any())

    def test_early_hits_and_uncovered_events(self):
        early = dict(all=torch.tensor([2]),halo=torch.tensor([2,3]),count=1)
        late = dict(inside=torch.tensor([2,3,4,8,11]),count=6)
        pts = torch.arange(10)
        pred = (pts,pts*0,(pts-3.).abs()[:,None].expand(-1,7))
        a = statistics(early,late,pred,'all')[0]
        b = statistics(early,late,pred,'halo')[0]
        self.assertEqual((a['new'],a['covered'],a['eligible'],a['hits']),(4,3,9,1))
        self.assertEqual((b['new'],b['covered'],b['eligible']),(3,2,8))


class LossTests(unittest.TestCase):
    def test_all_nine_relative_secants(self):
        x = torch.arange(12.).view(1,2,3,2)
        for scale in (0.,.5,1.,3.):
            self.assertAlmostEqual(float(relative(scale*x-5,x)),(scale-1)**2)

    def test_signed_chain_rule_and_gradient(self):
        h = torch.tensor([[1.,3.],[2.,1.]],requires_grad=True)
        w = torch.tensor([[.1,-.3],[.2,.4]],requires_grad=True)
        n = torch.tensor([[1.,0.],[0.,1.]])
        dh = torch.tensor([[-1.,0.],[0.,1.]])
        p = signed(h@w,h,n,dh)
        torch.testing.assert_close(p,torch.tensor([-.1,.4]))
        p.sum().backward()
        torch.testing.assert_close(w.grad,dh.T@n)

    def test_modes_share_random_tape_and_backpropagate(self):
        x = torch.arange(72.).reshape(12,3,2)/72.
        pair = torch.stack([torch.arange(10),torch.arange(10)+2],1)
        k = torch.arange(10)%2
        n = torch.tensor([[0.,1.]]).expand(10,-1)
        bank = (x,x,pair,k,n,torch.ones(10),n[:,None].expand(-1,2,-1),torch.tensor([4]))
        cfg = SimpleNamespace(steps=10,seed=1,batch=24)
        scale = nn.Parameter(torch.tensor(.1))
        def experts(moe,h):
            return h[:,None].expand(-1,2,-1),None
        net = SimpleNamespace(autoencoder=SimpleNamespace(decode=lambda h:scale*h),moe=None)
        state = torch.random.get_rng_state()
        ref = Separation(bank,'point',1.,cfg)
        with patch.dict(Separation.__call__.__globals__,experts=experts):
            for mode in MODES[1:]:
                item = Separation(bank,mode,1.,cfg)
                if mode=='focus':
                    torch.testing.assert_close(item.tape[:,::2],ref.tape[:,::2])
                    self.assertTrue((item.tape[:,1::2]==4).all())
                else:
                    torch.testing.assert_close(item.tape,ref.tape)
                scale.grad = None
                loss = item(net)
                loss.backward()
                self.assertTrue(torch.isfinite(loss) and scale.grad<0)
                self.assertEqual(int(item.step),1)
        torch.testing.assert_close(state,torch.random.get_rng_state())


if __name__=='__main__':
    unittest.main()
