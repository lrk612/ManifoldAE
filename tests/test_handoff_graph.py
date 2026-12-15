"""A gate can split into disconnected components even if all frames have owners."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from handoff_graph import graph_rows,summarize
    from handoff_split import Refined


class Connectivity(unittest.TestCase):
    def setUp(self):
        # Three independent runs, each longer than the largest neighbour count.
        x = torch.eye(3).repeat_interleave(torch.tensor([26,27,28]),dim=0)
        ids = torch.tensor([i for i in range(81) if i not in (25,52,80)])
        self.buf = x,ids,None
        gate = torch.nn.Linear(3,3,bias=False)
        with torch.no_grad():
            gate.weight.copy_(torch.tensor([[2.,0.,2.],[0.,2.,0.],[-2.,1.9,-2.]]))
        encoder = SimpleNamespace(encode=lambda x,t:x)
        def model(g,k):
            return SimpleNamespace(autoencoder=encoder,moe=SimpleNamespace(gate=g,experts=range(k)))
        child = Refined(gate,torch.tensor([0]),torch.tensor([[-10.,0.,10.]]),torch.zeros(1))
        self.models = dict(base=model(gate,3),split=model(child,4))

    def test_components_inactive_and_split(self):
        self.models['split_fit'] = copy.deepcopy(self.models['split'])
        rows = graph_rows(self.models,self.buf)
        self.assertEqual(len(rows),8)
        self.assertEqual({r['degree'] for r in rows},{8,24})
        for r in rows:
            support = int(r['role']=='support')
            self.assertEqual(r['points'],81+27*support)
            self.assertEqual(r['pieces'],3+support)
            if r['tag']=='base':
                self.assertEqual((r['K'],r['active'],r['disconnected']),(3,2+support,1))
                self.assertEqual((r['outside'],r['max_outside'],r['max_pieces']),(26,26,2))
                self.assertEqual((r['smallest'],r['largest']),(27,54))
            else:
                self.assertEqual(r['tag'],'split')
                self.assertEqual((r['K'],r['active'],r['disconnected']),(4,3+support,0))
                self.assertEqual((r['outside'],r['smallest'],r['largest']),(0,26,28))

    def test_missing_and_duplicate_rows(self):
        row = dict(tag='base',degree=8,role='owner',expert=0,points=81,pieces=1,outside=0)
        for rows in ([],[row],[row,row]):
            with self.assertRaises(ValueError):
                summarize(rows,dict(base=1),81)

    def test_missing_or_changed_gate_and_empty_input(self):
        with self.assertRaises(ValueError):
            graph_rows({},self.buf)
        with self.assertRaises(ValueError):
            graph_rows(self.models,(torch.empty(0,3),None,None))
        fitted = copy.deepcopy(self.models['split'])
        with self.assertRaises(ValueError):
            graph_rows(dict(self.models,other_fit=fitted),self.buf)
        fitted.moe.gate.bias.add_(.25)
        with self.assertRaises(ValueError):
            graph_rows(dict(self.models,split_fit=fitted),self.buf)


if __name__=='__main__':
    unittest.main()
