"""A spanning tree that cuts a ring must not count as an open chart."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from path_probe import inspect, order


class PathProbeTests(unittest.TestCase):
    def test_unordered_chain_and_rng(self):
        x = torch.linspace(-1.,1.,41,dtype=torch.double)[:,None]
        idx = torch.randperm(len(x),generator=torch.Generator().manual_seed(12))
        state = torch.random.get_rng_state()
        rows = inspect(x[idx])
        self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
        self.assertTrue(torch.equal(x[idx][order(x[idx])],x))
        for r in rows:
            self.assertEqual((r['components'],r['leaves'],r['branches']),(1,2,0))
            self.assertEqual((r['jaccard'],r['consensus'],r['open_path']),(1.,1.,1))
            self.assertAlmostEqual(r['length_ratio'],1.)
            self.assertAlmostEqual(r['endpoint_ratio'],40.)
            self.assertAlmostEqual(r['turn_max'],0.)

    def test_closed_ring_with_unique_largest_gap(self):
        t = torch.arange(99,dtype=torch.double)*(2*torch.pi/100)
        x = torch.stack((t.cos(),t.sin()),dim=1)
        rows = inspect(x)
        self.assertTrue(all(r['path'] for r in rows))
        self.assertEqual(rows[0]['consensus'],1.)
        self.assertLess(rows[0]['endpoint_over_max'],2.)
        self.assertEqual(rows[0]['open_path'],0)
        self.assertIsNone(order(x))

    def test_disconnected_and_duplicate_observations(self):
        x = torch.arange(8,dtype=torch.double)[:,None]
        split = torch.cat((x,x+50))
        self.assertTrue(all(r['components']==2 for r in inspect(split)))
        self.assertIsNone(order(split))
        repeat = torch.cat((x,x[:1]))
        self.assertEqual(inspect(repeat)[0]['duplicates'],2)
        self.assertIsNone(order(repeat))

    def test_invalid_input(self):
        for x in (torch.zeros(7,2),torch.ones(3,2),torch.full((10,1),float('nan'))):
            with self.assertRaises(ValueError):
                inspect(x)
