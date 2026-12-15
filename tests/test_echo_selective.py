from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from echo_margin import selective,penalty


class SelectiveTest(unittest.TestCase):
    def test_limits_and_relabeling(self):
        s = torch.tensor([[.9,.1],[.1,.9],[.25,.25]],dtype=torch.double)
        r = torch.tensor([[.01,.015],[.07,.08],[.025,.05]],dtype=torch.double)
        y = selective(s,r)
        torch.testing.assert_close(y[0],s[0])
        torch.testing.assert_close(y[1],s[1]-penalty(r[1]))
        torch.testing.assert_close(y[2],s[2]-.5*penalty(r[2]))
        torch.testing.assert_close(y.flip(1),selective(s.flip(1),r.flip(1)))

    def test_smooth_across_tie_and_clamps(self):
        s = torch.zeros((2,3),dtype=torch.double,requires_grad=True)
        r = torch.tensor([[.025,.0375,.05],[.018,.04,.06]],dtype=torch.double,requires_grad=True)
        y = selective(s,r)
        ds,dr = torch.autograd.grad(y.sum(),(s,r))
        self.assertTrue(torch.isfinite(ds).all() and torch.isfinite(dr).all())
        self.assertTrue(((y<=s)&(y>=s-penalty(r))).all())
