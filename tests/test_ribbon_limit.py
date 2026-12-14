"""Linear gate walls checked against direct logit differences on CPU."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import ribbon_limit as limit


class RibbonLimitTests(unittest.TestCase):
    def setUp(self):
        self.tensor = lambda x:torch.tensor(x,dtype=torch.double)

    def test_inactive_keeps_one_flattened_endpoint_and_includes_equality(self):
        scores = self.tensor([[[0.,.5,.2],[0.,0.,.4]],
                              [[.25,0.,.125],[.3,0.,.75]],
                              [[0.,.25,.1],[.4,.2,0.]]])
        r,j,k,slack = limit.inactive(scores,torch.tensor([0,1,2]))
        self.assertEqual(r.tolist(),[0,3])
        self.assertEqual(j.tolist(),[0,1])
        self.assertEqual(k.tolist(),[1,2])
        torch.testing.assert_close(slack,self.tensor([0.,.25]))
        walls = limit.inequalities(torch.eye(6,dtype=scores.dtype),torch.ones_like(scores.flatten(0,1)),
                                   (r,j,k,slack))
        V = torch.zeros_like(scores.flatten(0,1))
        V[0,0] = .25
        V[3,2] = .25
        # Raising the source invalidates the first witness. Raising the rival helps.
        torch.testing.assert_close(limit.residual(walls,V),self.tensor([.25,-.47]))

    def test_shared_domain_is_open_and_includes_a_third_rival(self):
        scores = self.tensor([[0.,.25,-.125],[0.,.5,0.],[0.,.25,-3.]])
        pair = torch.tensor([[0,1]]*3)
        r,j,k,slack = limit.shared(scores,pair)
        found = dict(zip(zip(r.tolist(),j.tolist(),k.tolist()),slack.tolist()))
        # The second landing is already outside. Rival 2 on the last row has slack >= 3.
        self.assertEqual(found,{(0,1,0):.25,(0,2,0):.625,(0,0,1):.75,(0,2,1):.875,
                                (2,1,0):.25,(2,0,1):.75})
        walls = limit.inequalities(torch.eye(3,dtype=scores.dtype),torch.ones_like(scores),
                                   (r,j,k,slack))
        V = torch.zeros_like(scores)
        V[0,2] = 1.
        self.assertGreater(float(limit.residual(walls,V).max()),0.)
        fixed,_ = limit.project(walls,V)
        new = scores+fixed
        self.assertTrue((new[[0,2]].amax(1,keepdim=True)-new[[0,2],:2]<.5).all())

    def test_gain_direction_slack_and_box_pruning(self):
        A = self.tensor([[.25,.5],[.2,.8],[.01,.01]])
        gain = self.tensor([[.4,.8],[.25,.75],[.1,.2]])
        spec = (torch.arange(3),torch.tensor([0,1,0]),torch.tensor([1,0,1]),
                self.tensor([.04,.25,.1]))
        walls = limit.inequalities(A,gain,spec)
        # Third wall cannot bind anywhere in the box. Other slacks reserve half or .03.
        torch.testing.assert_close(walls[-1],self.tensor([.02,.22]))
        V = self.tensor([[1.,0.],[0.,-.5]])
        torch.testing.assert_close(limit.residual(walls,V),
                                   self.tensor([.4*.25+.8*.25-.02,-.75*.4-.25*.2-.22]))
        self.assertTrue((limit.residual(walls,torch.zeros_like(V))<=0.).all())

    def test_radial_guard_uses_the_tightest_wall_after_box_clipping(self):
        V = self.tensor([[3.,-.5,.25],[0.,-.25,.75]])
        walls = (torch.eye(2,dtype=V.dtype),torch.tensor([0,0]),torch.tensor([1,1]),
                 V.new_ones(2),V.new_ones(2),self.tensor([.6,.025]))
        out,factor = limit.project(walls,V,cycles=0)
        self.assertAlmostEqual(factor,.999*min(.6/1.5,.025/.25))
        # Even the unconstrained third column gets the same scale.
        torch.testing.assert_close(out,V.clamp(-1.,1.)*factor)
        self.assertTrue((limit.residual(walls,out)<=0.).all())
        tight = (*walls[:-1],self.tensor([0.,.025]))
        out,factor = limit.project(tight,V,cycles=0)
        self.assertEqual(factor,0.)
        self.assertFalse(out.any())

    def test_projection_rescans_new_violations(self):
        V = self.tensor([[1.,-1.]])
        walls = (V.new_ones(2,1),torch.tensor([0,1]),torch.tensor([1,0]),
                 V.new_ones(2),V.new_ones(2),self.tensor([.1,.1]))
        # One 1.65-relaxed projection crosses the opposite wall.
        out,factor = limit.project(walls,V,cycles=1)
        gap = 1.65*(2.-.1)-2.
        self.assertAlmostEqual(factor,.999*.1/gap)
        torch.testing.assert_close(out,self.tensor([[-gap/2,gap/2]])*factor)
        self.assertTrue((limit.residual(walls,out)<=0.).all())
        repeated = tuple(v.repeat_interleave(4,0) for v in walls)
        torch.testing.assert_close(limit.project(repeated,V,cycles=1)[0],out)

    def test_protected_sets_after_combined_projection(self):
        gen = torch.Generator().manual_seed(612)
        rand = lambda *size:torch.rand(*size,generator=gen,dtype=torch.double)
        scores = rand(80,2,4)
        labels = torch.arange(80)%4
        landings = rand(60,4)
        pair = torch.tensor([[0,1],[2,3]]*30)
        A,B = rand(160,9).softmax(1),rand(60,9).softmax(1)
        gain,other = rand(160,4),rand(60,4)
        roots = limit.inequalities(A,gain,limit.inactive(scores,labels))
        joint = limit.inequalities(B,other,limit.shared(landings,pair))
        walls = tuple(torch.cat(v) for v in zip(roots,joint))
        V,_ = limit.project(walls,4.*rand(9,4)-2.)
        self.assertTrue((limit.residual(walls,V)<=1.e-12).all())
        self.assertTrue((V.abs()<=1.).all())
        def inside(s):
            return (s.amax(2)-s[torch.arange(80),:,labels]<.5).all(1)
        def shared(s):
            return (s.amax(1,keepdim=True)-s.gather(1,pair)<.5).all(1)
        self.assertTrue((~inside(scores)).any() and shared(landings).any())
        self.assertFalse((~inside(scores)&inside(scores+(gain*(A@V)).view_as(scores))).any())
        self.assertFalse((shared(landings)&~shared(landings+other*(B@V))).any())

    def test_empty_and_invalid_walls(self):
        V = self.tensor([[2.,-1.5]])
        walls = (V.new_ones(1,1),torch.tensor([0]),torch.tensor([1]),
                 V.new_ones(1),V.new_ones(1),V.new_zeros(1))
        out,factor = limit.project(tuple(a[:0] for a in walls),V)
        self.assertEqual(factor,1.)
        torch.testing.assert_close(out,V.clamp(-1.,1.))
        with self.assertRaises(ValueError):
            limit.project((*walls[:-1],V.new_full((1,),-.1)),V)
        with self.assertRaises(ValueError):
            limit.project((walls[0],walls[1],walls[1],*walls[3:]),V)
        with self.assertRaises(ValueError):
            limit.project(walls,V*torch.inf)
