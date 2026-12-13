"""Verify the scalar-coordinate length estimate against exact small examples."""
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from ordered_length import certificates,greedy,neighbors,variation


class OrderedLengthTests(unittest.TestCase):
    def test_incidence_on_disconnected_charts(self):
        x = torch.tensor([[0.],[2.],[1.],[1.],[100.],[102.],[200.]])
        orders = [torch.arange(4),torch.tensor([4,5]),torch.tensor([6])]
        length,d2 = variation(x,orders,2.)
        self.assertEqual(length,10.)
        self.assertEqual(d2,8.)
        b = next(certificates(x,orders,2.,.05))
        self.assertAlmostEqual(b['bound'],10.-.05*math.sqrt(56))

    def test_strides_and_block_boundaries(self):
        rng = torch.Generator().manual_seed(41)
        x = torch.randn(687,3,dtype=torch.double,generator=rng)
        y = x+.25*torch.randn(x.shape,dtype=x.dtype,generator=rng)
        ids = [torch.arange(523),torch.arange(523,len(x))]
        n = sum(float(x[i].diff(dim=0).norm(dim=1).sum()) for i in ids)
        self.assertAlmostEqual(n,variation(x,ids,1.)[0])
        eps = float((y-x).norm())/math.sqrt(len(x))
        actual = variation(y,ids,1.)[0]
        for b in certificates(x,ids,1.,eps):
            self.assertLessEqual(b['bound'],actual+1.e-10)
        with self.assertRaises(ValueError):
            list(certificates(x,[ids[0],ids[0]],1.))

    def test_changing_order_can_beat_the_fixed_order_bound(self):
        x = torch.tensor([[0.],[10.],[1.],[9.],[2.],[8.]])
        ids = torch.arange(6)
        shorter = greedy(x,ids)
        torch.testing.assert_close(shorter,torch.tensor([0,2,4,5,3,1]))
        cost = variation(x,[shorter],1.)[0]
        self.assertLess(cost,max(b['bound'] for b in certificates(x,[ids],1.)))

    def test_adjacency_uses_the_same_order_and_respects_endpoints(self):
        x = torch.tensor([[0.],[1.],[7.],[.08],[9.]],dtype=torch.double)
        y = torch.tensor([[0.],[1.],[7.],[.03],[7.]],dtype=torch.double)
        charts = [torch.tensor([0,3,1]),torch.tensor([2,4])]
        data = list(neighbors(x,y,charts,3,1.))
        self.assertEqual([(r['pair'],r['n']) for r in data],[('cross',3)])
        self.assertEqual(data[0]['incompatible'],1)
        self.assertAlmostEqual(data[0]['observed'],variation(x,charts,1.)[0])
        self.assertAlmostEqual(data[0]['decoded'],variation(y,charts,1.)[0])
        length,d2 = variation(x,charts,1.,.1)
        self.assertAlmostEqual(length,2.92)
        self.assertAlmostEqual(d2,4.)


if __name__=='__main__':
    unittest.main()
