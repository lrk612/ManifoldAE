"""Hand-computable checks for fixed, dropped and newly introduced handoffs."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from echo_edges import build,compare


class TestEchoEdges(unittest.TestCase):
    def test_paired_endpoints_and_no_cross_path_edges(self):
        x = torch.arange(8,dtype=torch.double)[:,None]
        err = torch.tensor([[.05,.06],[.07,.02],[.05,.06],[.05,.05],
                            [.01,.05],[.06,.01],[.07,.04],[.08,.08]],dtype=x.dtype)
        # Exactly .5 is outside the band. Exactly .05 is a successful reconstruction.
        a = torch.tensor([[.5,0],[0,.5],[.4,0],[0,.4],[0,.5],[0,.4],[.5,0],[.4,0]])
        b = torch.tensor([[1,0],[0,1],[1,0],[1,0],[0,1],[1,0],[0,1],[0,1]])
        row = compare(x,err,a,b,tracks=4)
        expected = dict(n=8,k=2,edges=4,unavailable=1,changed=4,rescued=1,damaged=1,
                        before_bad=2,after_bad=2,before_switches=2,after_switches=2,
                        before_fail=2,after_fail=2,before_inside=1,after_inside=0,
                        before_points=12,after_points=8,before_overlap=4,before_double_ok=1,
                        before_covered=6,after_covered=6,before_worst=.07,after_worst=.07)
        self.assertEqual({k:row[k] for k in expected},expected)
        for label,want in dict(both=(1,1,1,0,0),left=(1,1,0,1,0),right=(1,0,1,0,1),
                               neither=(1,1,1,0,0),union=(3,2,2,1,1),all=(4,3,3,1,1)).items():
            keys = ('edges','before_fail','after_fail','rescued','damaged')
            self.assertEqual(tuple(row[label+'_'+k] for k in keys),want)

    def test_undirected_graph_and_disconnected_support(self):
        # Two separate 9-point cliques. Expert 1 is only a candidate at two points in each.
        x = torch.cat([torch.arange(9),100+torch.arange(9)])[:,None].double()
        s = torch.zeros((18,2))
        s[:,0] = 1.
        s[[0,1,9,10],1] = .75
        measure = build(x)
        r = measure(torch.zeros_like(s),s,s)
        self.assertEqual((r['edges'],r['neither_edges'],r['before_worst']),(72,72,0.))
        for group,want in [('top',(1,2,9)),('band',(2,4,11))]:
            self.assertEqual(tuple(r['before_'+group+'_'+k] for k in
                                   ('active','components','off_main')),want)
        self.assertEqual(measure(torch.ones_like(s),s,s)['all_before_fail'],72)
        with self.assertRaises(ValueError):
            measure(s,s[:17],s)
        with self.assertRaises(ValueError):
            build(x,tracks=4)
