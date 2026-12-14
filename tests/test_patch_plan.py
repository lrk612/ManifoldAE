"""Frame, packed edge and compressed assignment indices must not be interchanged."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import patch_plan as plan
    from arc_search import pack


class PlanTests(unittest.TestCase):
    def setUp(self):
        # Packed edge IDs [0,1,2,3,4,5,6,7,8] start at frames [0,1,2,3,5,6,7,9,10].
        self.packed = pack([torch.arange(n,dtype=torch.double).view(1,n,1) for n in (5,4,3)])
        self.cache = [(torch.tensor(ij),torch.full((len(ij),2),.4,dtype=torch.double))
                      for ij in ([[3,4],[0,7],[4,6]],[[4,7]],[[2,6]])]
        ae = SimpleNamespace(encode=lambda x,t:x/t,decode=lambda h:h)
        # Expert 2 is inactive, but its root must remain in the wide conflict screen.
        moe = SimpleNamespace(gate=lambda h:h.new_tensor([0.,-.2,-2.]).expand(len(h),3),
                              experts=[lambda h:(h,h)]*3)
        self.net = SimpleNamespace(autoencoder=ae,moe=moe)
        self.buffer = plan.risk(self.net,self.packed,self.cache)
        self.group = plan.conflicts(self.net,self.packed,self.cache,1.)

    def assign(self):
        return plan.assign(self.net,self.packed,self.cache,self.buffer,1.)

    def test_compression_and_separate_runs(self):
        with patch.object(plan,'solve',wraps=plan.solve) as solver:
            y,meta = self.assign()
        cost,forbid,neighbors = solver.call_args.args
        # Selected edges are 0,2,3,4,6,7. Only 2 and 3 are contiguous in a run.
        np.testing.assert_array_equal(neighbors,[[1,2]])
        np.testing.assert_array_equal(forbid,[[2,3,0],[0,5,0],[3,4,0],[3,5,1],[1,4,2]])
        self.assertEqual(cost.shape,(6,3))
        self.assertEqual((meta['edges'],meta['neighbors'],meta['forbidden']),(6,1,5))
        self.assertEqual((meta['independent_bad'],meta['jointly_covered']),(3,5))
        self.assertEqual(torch.where(y>=0)[0].tolist(),[0,2,3,5,7,9])
        for k,(pair,_) in enumerate(self.cache):
            self.assertFalse((y[self.packed[1][pair]]==k).all(1).any())
        chosen = plan.restrict(self.group,y)
        r,b,j = plan.targets(chosen)
        self.assertEqual(len(r),4)
        self.assertTrue(torch.equal(y[self.group[4][r,b]],j))
        self.assertEqual(plan.diagnostics(self.net,self.group,chosen)['contradictions'],0)

    def test_worst_case_over_knots_and_repeated_root_sides(self):
        s = torch.zeros(6,5,3,dtype=torch.double)
        e = torch.zeros_like(s)
        a = torch.zeros(10,1,3,dtype=torch.double)
        b = torch.zeros_like(a)
        # Local edge 3 appears at site rows 1, 4, 6. Retain all maxima.
        e[0,2,:] = .051
        e[3,3,0] = .05
        a[1,0,1] = -7.48
        b[4,0,2] = .051
        a[6,0,0] = -4.
        with patch.object(plan,'alternatives',side_effect=[(s,e),(a,b)]), \
                patch.object(plan,'solve',wraps=plan.solve) as solver:
            y,meta = self.assign()
        costs = solver.call_args.args[0]
        np.testing.assert_array_equal(costs[3],[1.5,np.inf,np.inf])
        self.assertEqual((int(y[0]),int(y[5]),meta['no_candidate']),(-1,0,1))
        self.assertEqual(meta['jointly_covered'],4)

    def test_restriction_is_per_frame_and_does_not_mutate_errors(self):
        ids = self.group[4]
        self.assertEqual(ids.tolist(),[[3,5],[0,9],[5,7],[5,9]])
        y = torch.full((12,),-1,dtype=torch.long)
        y[5] = 2
        chosen = plan.restrict(self.group,y)
        keep = chosen[3].isfinite()
        self.assertTrue(self.group[3].isfinite().all())
        self.assertEqual(int(keep.sum()),3*6)
        self.assertTrue(keep[ids==5][:,:,2].all())
        r,b,j = plan.targets(chosen)
        self.assertEqual(r.tolist(),[0,2,3])
        self.assertEqual(b.tolist(),[1,0,0])
        self.assertEqual(j.tolist(),[2,2,2])
        y.fill_(-1)
        empty = plan.restrict(self.group,y)
        self.assertEqual(plan.diagnostics(self.net,self.group,empty),
                         dict(untargeted=4,hits=0,contradictions=0))

    def test_reject_infeasible_assignment(self):
        with patch.object(plan,'solve',return_value=(np.zeros(6,dtype=np.int64),{})):
            with self.assertRaisesRegex(ValueError,'Collision'):
                self.assign()
        s = torch.zeros(6,5,3,dtype=torch.double)
        a = torch.zeros(10,1,3,dtype=torch.double)
        with patch.object(plan,'alternatives',side_effect=[(s,s+1.),(a,a)]):
            with self.assertRaisesRegex(ValueError,'No usable'):
                self.assign()
        e = torch.zeros_like(s)
        e[0,:,1] = 1.
        with patch.object(plan,'alternatives',side_effect=[(s,e),(a,a)]), \
                patch.object(plan,'solve',return_value=(np.array([1,-1,-1,-1,-1,-1]),{})):
            with self.assertRaisesRegex(ValueError,'Ineligible'):
                self.assign()
