"""Small exhaustive controls for the two-level edge assignment problem."""
from itertools import product
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import patch_assign as assignment


def objective(y,cost,conflicts,neighbors,penalty):
    if any(y[i]==y[j]==k for i,j,k in conflicts):
        return (len(y)+1,np.inf)
    value = sum(cost[i,k] for i,k in enumerate(y) if k>=0)
    changes = sum(min(y[i],y[j])>=0 and y[i]!=y[j] for i,j in neighbors)
    return sum(k<0 for k in y),value+penalty*changes


class AssignmentTests(unittest.TestCase):
    def test_random_problems_against_enumeration(self):
        rng = np.random.default_rng(712)
        for n in (2,3,5,6):
            for penalty in (0.,.05,1.):
                cost = rng.random((n,3))
                cost[rng.random(cost.shape)<.4] = np.inf
                conflicts = rng.integers((0,0,0),(n,n,3),size=(2*n,3))
                neighbors = rng.integers(0,n,size=(n+1,2))
                options = [[-1,*np.flatnonzero(np.isfinite(r))] for r in cost]
                args = (cost,conflicts,neighbors,penalty)
                best = min(objective(y,*args) for y in product(*options))
                y,stats = assignment.solve(*args)
                score = objective(y,*args)
                self.assertEqual(y.dtype,np.int64)
                self.assertEqual(score[0],best[0])
                self.assertAlmostEqual(score[1],best[1])
                self.assertAlmostEqual(stats['objective'],score[1])
                self.assertEqual(stats['optimal'],1)

    def test_maximize_coverage_before_cost(self):
        # Greedy covers the cheap center. The expensive leaves can both be assigned.
        cost = [[0.],[1.e8],[1.e8]]
        y,s = assignment.solve(cost,[[0,1,0],[0,2,0]],[[0,1],[0,2]])
        self.assertEqual(y.tolist(),[-1,0,0])
        self.assertEqual(s['changes'],0)
        self.assertEqual(s['covered'],2)
        self.assertEqual(s['coverage_optimal'],1)
        self.assertEqual(s['objective'],2.e8)

    def test_potts_cost_unavailable_and_dropped_edges(self):
        cost = [[0.,2.],[1.,0.],[np.inf,np.inf],[np.inf,.01]]
        y,s = assignment.solve(cost,[],[[0,1],[1,2],[2,3]],1.5)
        self.assertEqual(y.tolist(),[0,0,-1,1])
        self.assertEqual(s['changes'],0)
        self.assertAlmostEqual(s['cost'],1.01)
        y,s = assignment.solve(cost,[],[[0,1],[1,2],[2,3]],.25)
        self.assertEqual(y.tolist(),[0,1,-1,1])
        self.assertEqual(s['changes'],1)
        self.assertAlmostEqual(s['objective'],.26)

    def test_empty_and_self_conflict(self):
        y,s = assignment.solve(np.empty((0,3)),[],[])
        self.assertEqual(y.shape,(0,))
        self.assertEqual(s['optimal'],1)
        cost = np.array([[0.,np.inf],[0.,3.]])
        y,s = assignment.solve(cost,[[0,0,0],[1,1,0]],[[0,1]])
        self.assertEqual(y.tolist(),[-1,1])
        self.assertEqual(cost[1,0],0.)
        self.assertEqual(s['dropped'],1)

    def test_timeout_never_claims_proof(self):
        with patch.object(assignment,'milp',return_value=SimpleNamespace(status=1,x=None)):
            y,s = assignment.solve([[0.],[1.],[2.]],[[0,1,0],[0,2,0]],[])
            self.assertEqual(y.tolist(),[0,-1,-1])
            self.assertEqual((s['coverage_optimal'],s['optimal']),(0,0))
            self.assertEqual((s['coverage_status'],s['cost_status']),(1,-1))
            y,s = assignment.solve([[0.,2.],[1.,0.]],[],[[0,1]])
            self.assertEqual((s['coverage_optimal'],s['optimal']),(1,0))
            self.assertEqual(s['cost_status'],1)

    def test_invalid_input(self):
        for a,c,b,p in [([[np.nan]],[],[],0.),([[-1.]],[],[],0.),
                        ([[1.]],[[0,0,1]],[],0.),([[1.]],[],[[-1,0]],0.),
                        ([[1.]],[],[],np.inf),([[1.]],[],[],-1.)]:
            with self.assertRaises(ValueError):
                assignment.solve(a,c,b,p)
