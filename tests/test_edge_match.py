"""Matching follows both branches of a crossing across adjacent time edges."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from edge_match import match


def roots(pairs,t):
    return torch.tensor(pairs,dtype=torch.long).reshape(-1,2),torch.tensor(t,dtype=torch.double).reshape(-1,2)


class EdgeMatchTests(unittest.TestCase):
    def test_no_roots_or_no_neighbors(self):
        empty = roots([],[])
        source = roots([[0,2]],[[.25,.25]])
        far = roots([[0,2]],[[.25,1.]])
        for old,new in ((source,empty),(empty,source),(source,far)):
            i,j,d = match(torch.arange(3),old,new)
            self.assertEqual((i.numel(),j.numel(),d.numel()),(0,0,0))
            self.assertEqual((i.dtype,j.dtype,d.dtype),(torch.long,torch.long,torch.double))

    def test_endpoint_reversal_and_run_boundaries(self):
        ids = torch.tensor([0,1,2,5,6,7])
        old = roots([[0,4],[2,0]],[[1.,.5],[1.,.125]])
        new = roots([[4,1],[3,0]],[[.5,0.],[0.,.125]])
        # Only the first point is a shared endpoint. The other crosses a run gap.
        i,j,d = match(ids,old,new,0.)
        self.assertEqual((i.tolist(),j.tolist(),d.tolist()),([0],[0],[0.]))
        self.assertFalse(len(match(ids,roots([[0,2]],[[0.,1.]]),new,10.)[0]))

    def test_inclusive_tolerance_and_distinct_candidates(self):
        ids = torch.arange(6)
        old = roots([[4,0],[1,4]],[[.5,.75],[.5,.5]])
        new = roots([[1,4]],[[.25,1.]])
        i,j,d = match(ids,old,new)
        self.assertEqual((len(i),j.tolist(),d.tolist()),(1,[0],[.5]))
        self.assertFalse(len(match(ids,old,new,.499)[0]))
        self.assertEqual(i.tolist(),match(ids,old,new)[0].tolist())

    def test_cardinality_before_cost(self):
        ids = torch.arange(4)
        def points(x,y):
            return roots([[0,3],[0,3]],[[x,0.],[y,0.]])
        # Greedy nearest would consume the only possible partner of row 1.
        i,j,d = match(ids,points(.25,0.),points(.125,.5),.25)
        self.assertEqual((i.tolist(),j.tolist(),d.tolist()),([0,1],[1,0],[.25,.125]))
        i,j,d = match(ids,points(.125,.875),points(.75,.25),1.)
        self.assertEqual((i.tolist(),j.tolist(),d.tolist()),([0,1],[1,0],[.125,.125]))

    def test_reject_invalid_frame_ids_fractions_and_tolerance(self):
        point = roots([[0,1]],[[.25,.5]])
        for ids,data,tol in [([2,2],point,.5),([1],point,.5),([1,2],point,-1.),
                             ([1,2],roots([[0,1]],[[.25,float('nan')]]),.5)]:
            with self.assertRaises(ValueError):
                match(torch.tensor(ids),point,data,tol)


if __name__=='__main__':
    unittest.main()
