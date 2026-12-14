"""Small direct controls for child coverage and independent crossing error floors."""
from itertools import product
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import patch_capacity as capacity
    import patch_split as cells


def covered(args):
    result = cells.cover(*(a.numpy() for a in args))
    if result['optimal']!=1:
        raise AssertionError('Small fixture should have a proven optimum.')
    return result['covered']


class SplitTests(unittest.TestCase):
    def test_score_and_error_thresholds(self):
        scores = torch.tensor([[[0.,-7.48,-7.479,-1.]]],dtype=torch.double)
        errors = scores.new_tensor([[[.05,.01,.05,.050001]]])
        with patch.object(cells,'alternatives',return_value=(scores,errors)):
            result = cells.valid(None,None,1.)
        self.assertEqual(result[0,0].tolist(),[[1,1],[0,1],[1,1],[0,0]])
        with patch.object(cells,'alternatives',return_value=(scores,errors*torch.inf)):
            with self.assertRaises(ValueError):
                cells.valid(None,None,1.)

    def test_both_cells_must_pass_the_shared_grid_endpoint(self):
        grid = torch.ones(2,5,2,dtype=torch.bool)
        grid[0,2,1] = False
        ends = torch.tensor([[1,0],[0,1]],dtype=torch.bool)
        local = torch.tensor([[1,1]])
        t = torch.tensor([[.5,.5]],dtype=torch.double)
        time = torch.nextafter(t,torch.tensor([[0.,1.]],dtype=torch.double))
        labels = torch.tensor([0])
        choices,parents,links = cells.split(grid,ends,local,time,labels,2)
        self.assertEqual(choices.tolist(),[[1,0],[1,0],[1,0],[0,1]])
        self.assertEqual(parents.tolist(),[0,0,1,1])
        self.assertEqual(links.tolist(),[[2,3,0]])
        for start,count in [(.5,2),(.25,4),(.3,3),(0.,1),(1.,1),(float('nan'),1)]:
            with self.assertRaises(ValueError):
                cells.split(grid,ends,local,t.new_full(t.shape,start),labels,count)

    def test_multiple_roots_in_one_cell_and_isolated_relaxation(self):
        grid = torch.ones(3,5,2,dtype=torch.bool)
        ends = torch.tensor([[1,0],[1,1],[0,1],[1,1]],dtype=torch.bool)
        local = torch.tensor([[0,1],[0,2]])
        t = torch.tensor([[.1,.2],[.4,.6]],dtype=torch.double)
        labels = torch.tensor([1,0])
        # Parent zero needs expert 0 at .1 and expert 1 at .4. A half edge cannot fit both.
        for parts,expected in [(1,2),(2,2),(4,3)]:
            args = cells.split(grid,ends,local,t,labels,parts)
            self.assertEqual(covered(args),expected)
        relaxed = cells.isolated(grid,ends,local,labels)
        self.assertEqual(relaxed[1].tolist(),[0,1,2,0,1,0,2])
        self.assertEqual(relaxed[2].tolist(),[[3,4,1],[5,6,0]])
        self.assertEqual(covered(relaxed),3)
        grid[2,2] = False
        self.assertEqual(covered(cells.isolated(grid,ends,local,labels)),2)

    def test_crossing_restricts_only_the_incident_cell(self):
        grid = torch.ones(2,5,2,dtype=torch.bool)
        grid[1,:,1] = False
        grid[0,-1,1] = False
        local = torch.tensor([[1,0]])
        ends = torch.ones(2,2,dtype=torch.bool)
        t = torch.tensor([[.7,.1]],dtype=torch.double)
        labels = torch.tensor([0])
        # Each whole edge requires chart 0. After splitting, the first half of edge 0
        # can choose chart 1 at the crossing while its final endpoint stays in chart 0.
        self.assertEqual(covered(cells.split(grid,ends,local,t,labels,1)),1)
        self.assertEqual(covered(cells.split(grid,ends,local,t,labels,2)),2)


def dummy(errors):
    def expert(j):
        def decoder(z):
            return torch.stack((z[:,0],errors[z[:,0].round().long(),j]),1)
        return SimpleNamespace(encoder=lambda h:h,decoder=decoder)
    ae = SimpleNamespace(encode=lambda x,t:x/t,decode=lambda z:z)
    return SimpleNamespace(autoencoder=ae,moe=SimpleNamespace(experts=[expert(0),expert(1)]))


class CapacityTests(unittest.TestCase):
    def test_independent_floors_match_all_expert_pairs(self):
        rng = torch.Generator().manual_seed(924)
        for K in (2,3,5):
            err = torch.rand(17,2,K,dtype=torch.double,generator=rng)
            labels = torch.randint(K,(len(err),),generator=rng)
            before = err.clone()
            best,paired = capacity.floor(err,labels)
            self.assertTrue(torch.equal(err,before))
            for i,(a,b) in enumerate(err.tolist()):
                forbidden = int(labels[i])
                values = {(u,v):max(a[u],b[v]) for u,v in product(range(K),repeat=2)}
                self.assertEqual(float(best[i]),min(values.values()))
                del values[forbidden,forbidden]
                self.assertEqual(float(paired[i]),min(values.values()))

    def test_forced_uncovered_and_threshold(self):
        x = torch.zeros(6,2,dtype=torch.double)
        x[:,0] = torch.arange(6)
        err = x.new_tensor([[.01,.06],[.02,.08],[.07,.09],[.04,.02],[.05,.01],[.07,.02]])
        updated = err.clone()
        updated[0,1] = .03
        updated[4,0] = .051
        net = dict(base=dummy(err),trial=dummy(updated))
        # The first two roots forbid (0,0), the last one forbids (1,1).
        base,trial = capacity.evaluate(net,[x[:4],x[4:]],1.)
        self.assertEqual((base['roots'],base['uncovered'],base['forced'],base['bad']),(3,1,1,2))
        self.assertEqual((trial['bad'],trial['lost'],trial['rescued']),(2,1,1))
        self.assertAlmostEqual(base['pair_p95'],.069)
        self.assertAlmostEqual(base['point_max'],.07)
        self.assertAlmostEqual(trial['pair_max'],.07)
        net['trial'].moe.experts[1].encoder = lambda h:h+1.
        with self.assertRaisesRegex(ValueError,'coordinates'):
            list(capacity.evaluate(net,[x[:4],x[4:]],1.))

    def test_invalid_floors(self):
        err = torch.ones((1,2,2),dtype=torch.double)
        for e,k in [(err,-1),(err,2),(err[:,:,:1],0),(err*torch.inf,0),(-err,0)]:
            with self.assertRaises(ValueError):
                capacity.floor(e,torch.tensor([k]))
