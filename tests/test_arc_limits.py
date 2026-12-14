"""Independent checks of routing budgets and fixed-root comparisons."""
from itertools import product
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from arc_eval import compare
    from arc_gate import reachable,variation
    from arc_limits import bounds


class ArcLimitTests(unittest.TestCase):
    def test_bounds_match_exhaustive_extreme_changes(self):
        # Dyadic scores put all finite breakpoints exactly on the budget grid.
        g = torch.Generator().manual_seed(29)
        s = torch.randint(-6,7,(24,2,4),generator=g).double()/8
        e = torch.randint(4,7,s.shape,generator=g).double()/100
        e[0] = .06
        corners = s.new_tensor(list(product((0.,-1.),repeat=4)))
        for k in range(4):
            remove,accurate = bounds(s,e,k)
            self.assertTrue((remove<=accurate).all())
            for n in range(17):
                budget = n/8
                # Every corner, independently at either side of the crossing.
                new = s[:,:,None]+budget*corners
                high = new.amax(3)
                off = high-new[...,k]>=.5
                fits = ((new==high[...,None])&(e[:,:,None]<=.05)).any(3)
                torch.testing.assert_close(remove<=budget,off.any((1,2)))
                torch.testing.assert_close(accurate<=budget,(off&fits).any((1,2)))

    def test_ties_are_allowed_but_old_expert_cannot_substitute_itself(self):
        s = torch.tensor([[[0.,.5,-.25],[1.,0.,0.]],[[1.,.75,0.],[0.,0.,0.]]],
                         dtype=torch.double)
        e = torch.full_like(s,.06)
        e[:,:,0] = 0.
        e[0,0,2] = .05
        cost,fit = bounds(s,e,0)
        # At budget .75 expert 2 ties with expert 1, which is inaccurate.
        torch.testing.assert_close(cost,s.new_tensor([0.,.5]))
        torch.testing.assert_close(fit,s.new_tensor([.75,torch.inf]))

    def test_variation_preserves_nonzero_edge_slopes(self):
        old = torch.tensor([[1.,0.,-2.],[0.,1.,-2.],[.5,.5,-2.],[.5,.5,-2.]])
        # Each of 0 and 1 is close at only one endpoint of the first edge.
        loss = variation(old,torch.tensor([0,2]),.25)
        shift = torch.tensor([[-1.,0.,-10.],[0.,0.,0.],[-.1,0.,0.],[-.1,0.,0.]])
        self.assertEqual(float(loss(shift)),0.)
        def slope(s):
            gap = s[:,0]-s[:,1]
            return gap[1::2]-gap[::2]
        torch.testing.assert_close(slope(old+shift),slope(old)*.5)
        # Reversing the first edge and changing a flat edge incur separate costs.
        shift[0,0] = -2.25
        shift[2,0],shift[3,0] = -.25,0.
        self.assertAlmostEqual(float(loss(shift)),1.25**2+.25**2)

    def test_reachable_excludes_both_own_endpoints(self):
        x = torch.tensor([[-2.],[0.],[1.],[4.],[10.]])
        owner = torch.tensor([0,1,2,2,1])
        scores = torch.nn.functional.one_hot(owner,3).double()
        point = x.new_full((3,1),.5)
        edge = torch.ones(3,dtype=torch.long)
        query = torch.arange(3)
        for n,expected in [(1,[True,False,False]),(2,[True,False,True]),(24,[True]*3)]:
            self.assertEqual(reachable(x,scores,point,edge,query,n).tolist(),expected)
        empty = reachable(x[1:3],scores[1:3],point,edge-1,query)
        self.assertFalse(empty.any())

    def test_compare_tracks_losses_and_additions_at_equal_totals(self):
        p = torch.tensor([[0.],[.04],[1.],[1.2],[2.],[2.004],[3.],[3.02]],dtype=torch.double)
        old = p.new_tensor([[1.,0.],[0.,.6],[0.,.25],[1.,0.]]).repeat_interleave(2,0)
        new = old.clone()
        new[0,0] -= 1.5  # One side exactly leaves the open support.
        new[2:4,1] -= 1.
        new[4,1] -= .5   # Only one side changes owner.
        error = torch.zeros_like(p)
        error[3] = .06
        def model(s):
            ae = SimpleNamespace(encode=lambda x,t:x/t,decode=lambda y:y)
            moe = SimpleNamespace(gate=lambda h:s,experts=[lambda h:(h+error,None)])
            return SimpleNamespace(autoencoder=ae,moe=moe)
        models = dict(base=model(old),changed=model(new))
        cache = [(torch.arange(8).view(4,2),p.new_zeros(4,2))]
        before,after = compare(models,None,cache,1.,exact=[p])
        for row in (before,after):
            self.assertEqual([row[k] for k in ('total','inside','owned','far','top_far')],
                             [4,3,2,2,2])
        self.assertEqual([after[k] for k in ('added','removed','new_top','lost_top')],[1]*4)
        self.assertEqual((before['accurate'],after['accurate']),(2,1))
        self.assertAlmostEqual(before['max_distance'],.04)
        self.assertAlmostEqual(after['max_distance'],.2)
        new[0,0] = old[0,0]-2.01
        with self.assertRaises(ValueError):
            list(compare(models,None,cache,1.,exact=[p]))


if __name__=='__main__':
    unittest.main()
