"""Geometry penalties use an immutable observation graph and fixed chart coordinates."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import slope_fit as fit
    from span_field import MoE_BottleneckNet


class InverseTest(unittest.TestCase):
    def test_induced_edges(self):
        x = torch.tensor([0.,.1,.2,1.,1.1,1.2],dtype=torch.double)[:,None]
        graph = fit.neighbors(x,count=2)
        self.assertIsNone(fit.restrict(graph,torch.tensor([1,0,0,0,0,1],dtype=torch.bool)))
        mask = torch.tensor([0,1,1,1,1,0],dtype=torch.bool)
        a,b,d = fit.restrict(graph,mask)
        self.assertEqual(list(zip(a.tolist(),b.tolist())),[(0,1),(2,3)])
        torch.testing.assert_close(d,torch.full_like(d,.1))

    def test_one_sided_and_scaled(self):
        x = torch.tensor([0.,1.,3.,4.],dtype=torch.double)[:,None]
        g = fit.neighbors(x)
        limit = fit.variation(.5*x,g)
        self.assertAlmostEqual(float(fit.penalty(x,g)),1.)
        self.assertAlmostEqual(float(fit.penalty(.3*x,g,limit)),0.)
        self.assertAlmostEqual(float(fit.penalty(.7*x,g,limit)),.04)
        self.assertAlmostEqual(float(fit.penalty(.7*x*3,fit.neighbors(x*3),limit)),.04)
        self.assertIsNone(fit.neighbors(torch.zeros_like(x)))
        self.assertEqual(float(fit.penalty(x,None)),0.)

    def test_decoder_is_the_only_change(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(78)
            base = MoE_BottleneckNet(64,intrinsic_dim=2,n_experts=2).double().eval().requires_grad_(False)
            x = torch.randn(48,64,dtype=torch.double)
            for mode in ('retain','local','guard'):
                net = deepcopy(base)
                row = fit.repair(net,base,x,1,8.,mode,fit.neighbors(x),steps=5)
                self.assertLess(row['loss1'],row['loss0'])
                changed = [k for k,v in net.state_dict().items() if not v.equal(base.state_dict()[k])]
                self.assertTrue(changed)
                self.assertTrue(all(k.startswith('moe.experts.1.decoder.') for k in changed))
                self.assertEqual(row['slope0']==0.,mode!='local')
