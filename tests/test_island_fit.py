"""The extra gate is trained without the order of samples or hidden states."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import island_fit as fit
    import island_eval as audit


class IslandTest(unittest.TestCase):
    def test_mass_and_order(self):
        # Two separated winner pieces with one extra candidate on each side.
        x = torch.arange(32).float()[:,None]
        s = torch.tensor([[2.,0.]]*12+[[0.,.3]]+[[0.,2.]]*10+[[0.,.3]]+[[2.,0.]]*8)
        tags,screen = fit.teachers(x,s,2)
        self.assertEqual(list(tags),[0])
        ids,t = tags[0]
        self.assertEqual(screen[0]['second'],8)
        self.assertEqual(int((t['island']>0).sum()),9)
        self.assertEqual(int((t['axis']>0).sum()),9)
        self.assertEqual(ids[t['island']>0].tolist(),list(range(23,32)))
        tags2,_ = fit.teachers(x.flip(0),s.flip(0),2)
        torch.testing.assert_close(tags2[0][1]['island'].flip(0),t['island'])
        self.assertEqual(fit.teachers(x,s,5)[0],{})

    def test_direct_lineage(self):
        old = torch.nn.Linear(4,3)
        old.parents = torch.tensor([0,1,1])
        net = SimpleNamespace(moe=SimpleNamespace(n_experts=3,gate=old))
        p = torch.randn(6,4)
        scores = old(p)
        current = audit.relative(net,3).moe.gate
        self.assertFalse(hasattr(current,'parents'))
        torch.testing.assert_close(scores,current(p),atol=0,rtol=0)
