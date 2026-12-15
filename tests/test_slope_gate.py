"""The learned scalar changes the penalty without changing any expert output."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import slope_gate as gate


class TestSlopeGate(unittest.TestCase):
    def test_minimum(self):
        a = torch.tensor([[2.,1.,0.],[0.,2.,5.]],dtype=torch.double)
        r = torch.tensor([[.034,.01,.2],[.05,.01,.035]],dtype=torch.double)
        b = gate.calibrate(a,r,r)
        self.assertGreater(b['beta'],1.)
        self.assertLess(b['loss1'],b['loss0'])
        u = torch.tensor(b['beta'],dtype=torch.double,requires_grad=True)
        old = gate.scores(a,r,'metric',u)
        q = old.masked_fill(r>.025,-torch.inf).softmax(1)
        loss = -(q*gate.scores(a,r,'gain',u).log_softmax(1)).sum()+.5*(u-1.)**2
        self.assertAlmostEqual(float(loss),b['loss1'])
        loss.backward()
        self.assertAlmostEqual(float(u.grad),0.)

    def test_no_candidate_and_all_candidates(self):
        a = torch.tensor([[1.,2.,3.]],dtype=torch.double)
        r = torch.tensor([[.034,.014,.045]],dtype=torch.double)
        for v in (0.,.08):
            params = gate.calibrate(a,r,torch.full_like(r,v))
            self.assertEqual(params['beta'],1.)
            self.assertEqual(params['loss0'],params['loss1'])
            self.assertEqual(params['available'],int(v==0.))

    def test_untrained_ranking_control(self):
        a = torch.tensor([[1.,2.,3.]],dtype=torch.double)
        r = torch.tensor([[.01,.02,.04]],dtype=torch.double)
        torch.testing.assert_close(gate.scores(a,r,'rank',2.),gate.scores(-a,r,'rank',1.))
        eq = gate.scores(a,r,'metric',1.)
        torch.testing.assert_close(eq,gate.scores(a,r,'gain',1.))
        self.assertTrue(torch.equal(eq[:,:2],a[:,:2]))
        with self.assertRaises(ValueError):
            gate.scores(a,r,'unknown',1.)
