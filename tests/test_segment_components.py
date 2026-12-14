"""Component counts and route changes on shared, time-aware observation graphs."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix
import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from arc_limits import adjacency
    from segment_components import changes,evaluate,fragments,graphs


def model(gate):
    ae = SimpleNamespace(encode=lambda x,t:x/t)
    return SimpleNamespace(autoencoder=ae,moe=SimpleNamespace(gate=gate))


class SegmentComponentTests(unittest.TestCase):
    def test_time_statistics_are_per_run_and_count_only_unbroken_returns(self):
        owner = np.array([[0,1,0,0,0,0],[0,1,1,0,0,0],[0,1,1,1,0,0],
                          [0,1,1,1,1,0],[0,1,2,0,0,0],[1,1,1,1,1,1]])
        self.assertEqual(changes(owner),dict(edges=30,switches=11,returns1=1,returns3=3))
        self.assertEqual(changes(np.array([[0,0,1],[0,1,0]])),
                         dict(edges=4,switches=3,returns1=1,returns3=1))
        self.assertEqual(changes(np.array([[0,1,0,1]]))['returns1'],2)

    def test_open_support_and_ties(self):
        run = torch.zeros(1,4,1,dtype=torch.double)
        gate = model(lambda x:x.new_tensor([[0.,0.,-.5],[0.,.5,.25],[.25,.5,0.],[1.,0.,0.]]))
        r, = evaluate(dict(test=gate),run)
        self.assertEqual([r[k] for k in ('n','K','owner_points','support_points')],[4,3,4,7])
        self.assertEqual([r[k] for k in ('owner_active','support_active','switches','returns3')],[2,3,2,1])
        self.assertEqual((r['owner_pieces12'],r['support_pieces12']),(2,3))

    def test_search_is_shared_and_time_edges_never_bridge_runs(self):
        # 13 points in either cluster. At 12 neighbors, all spatial links stay within.
        x = torch.arange(13,dtype=torch.double)
        run = torch.stack([x,x+100])[:,:,None]
        gate = model(lambda u:torch.zeros_like(u))
        with patch.object(torch,'cdist',wraps=torch.cdist) as calc:
            a,b = evaluate(dict(a=gate,b=gate),run)
        self.assertEqual(calc.call_count,1)
        self.assertEqual(dict(a,tag='b'),b)
        self.assertEqual([a[k] for k in ('owner_pieces12','owner_outside12','support_pieces24',
                                         'support_outside24','edges')],[2,13,1,0,24])
        r, = evaluate(dict(a=gate),run.reshape(1,26,1))
        self.assertEqual([r[k] for k in ('owner_pieces12','owner_outside12',
                                         'knn_owner_pieces12','knn_owner_outside12')],[1,0,2,13])

    def test_component_counts_do_not_bridge_excluded_vertices(self):
        graph = csr_matrix(np.eye(6,k=1))
        masks = np.array([[1,1,0,1,1,1],[1,0,1,0,1,0],[0,0,0,0,0,0]],dtype=bool).T
        self.assertEqual(fragments(graph,masks),(5,4))

    def test_matches_arc_limits_for_degree_24(self):
        run = torch.randn(3,19,4,generator=torch.Generator().manual_seed(1),dtype=torch.double)
        ids = torch.arange(57).reshape(3,19)[:,:-1].flatten()
        ref = dict(adjacency(run.flatten(0,1),ids))[24]
        got, = [graph for prefix,k,graph in graphs(run) if not prefix and k==24]
        self.assertEqual((got.maximum(got.T)!=ref).nnz,0)

    def test_singletons_and_invalid_inputs(self):
        x = torch.ones(1,1,1,dtype=torch.double)
        gate = model(lambda u:u)
        r, = evaluate(dict(base=gate),x)
        self.assertEqual((r['owner_pieces12'],r['switches'],r['edges']),(1,0,0))
        for invalid in (x[:0],x[0],x.long(),x*torch.nan):
            with self.assertRaises(ValueError):
                evaluate(dict(base=gate),invalid)
        with self.assertRaises(ValueError):
            evaluate(dict(bad=model(lambda u:u*torch.inf)),x)


if __name__=='__main__':
    unittest.main()
