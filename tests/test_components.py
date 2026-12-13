"""Small exact checks for graph connectivity, path barriers and coverage."""
from itertools import product
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix, triu
from scipy.sparse.csgraph import connected_components

ATLAS = Path(__file__).resolve().parents[1] / 'experiments/atlas'
with patch.object(sys, 'path', [str(ATLAS), *sys.path]):
    import component_bound as cb
    from connected_fit import grow
    from path_audit import audit, _barriers


def line(n):
    return csr_matrix(np.eye(n,k=1)+np.eye(n,k=-1))


class PathTests(unittest.TestCase):
    def test_seed_and_open_margin(self):
        # Increasing spacings give a path with symmetric 1-NN. The strongest
        # seed of expert 0 is in the smaller of its two connected pieces.
        x = np.array([0.,1.,2.1,3.3,4.6,6.])[:,None]
        scores = np.c_[[3.,2.,-1.5,1.,1.,1.],np.zeros(6)]
        top,wide,edge = audit(x,scores,(1,),(0.,.5,1.5))
        self.assertEqual((top['active'],top['components'],top['disconnected']),(2,3,1))
        self.assertEqual((top['off_main'],top['tiny'],top['above_one']),(2,1,3))
        self.assertEqual([r['extra_margin'] for r in (top,wide,edge)],[1.5,1.,0.])
        self.assertEqual(edge['disconnected'],1)  # Equality is still outside.

    def test_ties_and_unreachable_components(self):
        x = np.array([0.,1.,10.,11.])[:,None]
        top,wide = audit(x,np.zeros((4,2)),(1,))
        # Top1 breaks equal scores by index. Positive margins include both.
        for r,k in [(top,1),(wide,2)]:
            self.assertEqual((r['active'],r['components'],r['unreachable']),(k,2*k,2*k))
            self.assertIsNone(r['extra_margin'])
            self.assertEqual((r['finite_extra'],r['above_one']),(0.,0))

    def test_minimax_against_all_pairs(self):
        # The longer path 0-2-3-4 avoids the large deficit at 1. Node 5 is isolated.
        a = np.zeros((6,6))
        a[[0,1,0,2,3],[1,4,2,3,4]] = 1
        gap = np.array([0.,3.,0.,.75,.5,0.])
        upper = triu(csr_matrix(a),format='csr')
        cost = np.where(a+a.T,np.maximum.outer(gap,gap),np.inf)
        np.fill_diagonal(cost,gap)
        for k in range(len(gap)):
            cost = np.minimum(cost,np.maximum.outer(cost[:,k],cost[k]))
        for seed in range(len(gap)):
            np.testing.assert_array_equal(_barriers(upper,upper.nonzero(),gap,seed),cost[seed])


class CoverageTests(unittest.TestCase):
    def test_overlap_and_abstention(self):
        error = np.ones((9,4))
        error[[0,1,2,4,5,8],0] = .05
        error[:3,1] = 0.
        error[5:7,2] = 0.
        # Expert 0 takes {4,5} instead of the largest component, together
        # with expert 1 on {0,1,2} and expert 2 on {5,6}. Expert 3 abstains.
        result = cb.check_ks(line(9),error)
        self.assertEqual(result,dict(no_expert=2,components=5,exact=1,covered=6,
                                     uncovered=3,connectivity_cost=1))

    def test_against_all_connected_subsets(self):
        # On a path, all connected subsets are intervals. Include the empty set.
        rng = np.random.default_rng(42)
        adj = line(7)
        for _ in range(24):
            good = rng.integers(2,size=(7,3)).astype(bool)
            choices = [[set()]+[set(range(i,j)) for i in range(7) for j in range(i+1,8)
                                if mask[i:j].all()] for mask in good.T]
            expected = max(len(set.union(*sets)) for sets in product(*choices))
            self.assertEqual(cb.bound(adj,(~good).astype(float))['covered'],expected)

    def test_unresolved_search_does_not_return_incumbent(self):
        solve = cb._maximum
        with patch.object(cb,'_maximum',lambda groups:solve(groups,budget=1)):
            result = cb.bound(line(3),np.array([[0.],[1.],[0.]]))
        self.assertEqual(result['exact'],0)
        for key in ('covered','uncovered','connectivity_cost'):
            self.assertIsNone(result[key])

    def test_growth_connects_fragments_and_keeps_seeds(self):
        adj = line(8)
        scores = np.c_[[1.,1.,1.,-.1,2.,-1.,-1.,-1.],np.zeros(8)]
        labels = grow(adj,scores)
        np.testing.assert_array_equal(labels,[0,0,0,0,0,1,1,1])
        for k in range(2):
            mask = labels==k
            self.assertEqual(connected_components(adj[mask][:,mask],directed=False)[0],1)
