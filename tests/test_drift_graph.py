"""Count only fragmentation introduced by restricting a parent's graph."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import diags
import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from drift_graph import fragments,measure,origins
    from handoff_graph import graph_rows
    from handoff_split import MaxRefined


class DriftGraph(unittest.TestCase):
    def test_inherited_disconnection_and_new_split(self):
        # A-B-C is one trajectory, D stands alone. The first child gets A, C and D.
        x = torch.eye(4).repeat_interleave(torch.tensor([26,27,28,29]),dim=0)
        buf = x,torch.tensor([i for i in range(len(x)-1) if i!=80]),None
        gate = torch.nn.Linear(4,2)
        with torch.no_grad():
            gate.weight.zero_()
            gate.bias.copy_(torch.tensor([0.,-2.]))
        split = MaxRefined(gate,torch.tensor([0]),torch.tensor([[-4.,4.,-4.,-4.]]),torch.zeros(1))
        def net(f,K):
            m = torch.nn.Module()
            m.autoencoder = SimpleNamespace(encode=lambda x,t:x)
            m.moe = torch.nn.Module()
            m.moe.gate,m.moe.n_experts,m.moe.experts = f,K,range(K)
            return m
        models = dict(base=net(gate,2),split=net(split,3),split_fit=net(split,3))
        reference = {(r['tag'],r['degree']):r for r in graph_rows(models,buf) if r['role']=='support'}
        rows = fragments(models,buf)
        self.assertEqual(len(rows),4)
        for r in rows:
            q = reference[r['tag'],r['degree']]
            for k in ('K','active','points','pieces','outside'):
                self.assertEqual(r[k],q[k])
            self.assertEqual(r['parent_pieces'],2)
            value = r['inherited'],r['extra'],r['outside'],r['detached']
            self.assertEqual(value,(2,0,29,0) if r['tag']=='base' else (3,1,54,26))

    def test_overlap_and_empty_child_do_not_create_fragments(self):
        g = diags(np.ones(4),1,shape=(5,5),format='csr')
        old = origins(g,np.ones((5,1),bool))
        support = np.array([[1,0,0],[1,0,0],[1,1,0],[0,1,0],[0,1,0]],bool)
        r = measure(g,old,support,np.array([0,0,0]))
        self.assertEqual((r['points'],r['active'],r['inherited'],r['extra'],r['detached']),(6,2,2,0,0))
        support[0] = False
        with self.assertRaises(ValueError):
            measure(g,old,support,np.array([0,0,0]))


if __name__=='__main__':
    unittest.main()
