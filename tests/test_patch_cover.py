"""Check simultaneous whole-edge coverage against exhaustive child assignments."""
from itertools import product
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import patch_cover as grouped


def exhaustive(valid,parents,conflicts):
    per_group = []
    for p in np.unique(parents):
        choices = [np.flatnonzero(row) for row in valid[parents==p]]
        per_group.append([(-1,)*len(choices),*product(*choices)])
    labels = np.empty(len(valid),dtype=int)
    best = 0
    for assignment in product(*per_group):
        for p,colors in enumerate(assignment):
            labels[parents==p] = colors
        if not any(labels[i]==labels[j]==k for i,j,k in conflicts):
            best = max(best,sum(colors[0]>=0 for colors in assignment))
    return best


class GroupedTests(unittest.TestCase):
    def test_random_instances_and_permuted_parents(self):
        rng = np.random.default_rng(13081)
        for n in (2,4,6):
            for repeat in range(15):
                parents = rng.permutation(np.arange(n)//2)
                valid = rng.random((n,2))>.18
                conflicts = rng.integers((0,0,0),(n,n,2),size=(n+1,3))
                expected = exhaustive(valid,parents,conflicts)
                result = grouped.cover(valid,parents,conflicts)
                self.assertEqual(result['covered'],expected)
                self.assertEqual(result['upper'],expected)
                self.assertEqual(result['optimal'],1)

    def test_missing_child_drops_siblings_before_peeling(self):
        valid = np.array([[0,0],[1,0],[1,0],[1,1]],dtype=bool)
        out = grouped.cover(valid,[0,0,1,2],[[1,2,0],[2,3,1]])
        self.assertEqual((out['forced'],out['covered'],out['status']),(1,2,-1))

    def test_cascade_and_duplicate_conflicts(self):
        # Color zero on the first child is free. Each removed child liberates the next.
        valid = np.ones((6,2),dtype=bool)
        valid[-1,0] = False
        rows = [[i,i+1,1-i%2] for i in range(5)]
        out = grouped.cover(valid,np.arange(6),rows+rows)
        self.assertEqual((out['covered'],out['core_children'],out['status']),(6,0,-1))

    def test_common_parent_and_same_child_are_different(self):
        valid = np.ones((4,1),dtype=bool)
        out = grouped.cover(valid,[0,0,1,1],[[0,1,0]])
        self.assertEqual((out['forced'],out['covered'],out['core_parents']),(0,1,1))
        out = grouped.cover(valid,[0,0,1,1],[[0,0,0]])
        self.assertEqual((out['forced'],out['covered'],out['core_parents']),(1,1,0))
        self.assertTrue(valid.all())

    def test_maximize_parent_count_not_child_count(self):
        out = grouped.cover(np.ones((6,1),bool),[0,0,0,0,1,2],[[0,4,0],[1,5,0]])
        self.assertEqual((out['covered'],out['dropped'],out['optimal']),(2,1,1))

    def test_timeout_keeps_feasible_bounds(self):
        args = (np.ones((3,1),bool),[0,1,2],[[0,1,0]])
        with patch.object(grouped,'milp',return_value=SimpleNamespace(status=1,x=None)):
            out = grouped.cover(*args)
            self.assertEqual((out['covered'],out['upper'],out['optimal']),(1,3,0))
        incumbent = SimpleNamespace(status=1,x=np.array([1.,0.,1.,0.]))
        with patch.object(grouped,'milp',return_value=incumbent):
            out = grouped.cover(*args)
            self.assertEqual((out['covered'],out['upper'],out['optimal']),(2,3,0))
            incumbent.x[:] = 1.
            with self.assertRaises(ArithmeticError):
                grouped.cover(*args)

    def test_invalid_indices_and_empty_inputs(self):
        out = grouped.cover(np.empty((0,3),bool),np.empty(0,dtype=np.int64),[])
        self.assertEqual((out['parents'],out['covered'],out['optimal']),(0,0,1))
        for parents,conflicts in [([0,2],[]),([0,-1],[]),([0,1],[[0,2,0]]),
                                  ([0,1],[[0,1,-1]]),([0,1],[[0,1,1]])]:
            with self.assertRaises(ValueError):
                grouped.cover(np.ones((2,1),bool),parents,conflicts)
