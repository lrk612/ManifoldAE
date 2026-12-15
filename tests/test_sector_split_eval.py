"""Checks for child chart pairing and held-out ownership."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from scipy.sparse import csr_matrix

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import sector_split_eval as audit


class TestSectorSplitEval(unittest.TestCase):
    def setUp(self):
        self.parents = torch.tensor([0,1,0])

    def test_gate_preserves_scores_and_parent_candidate_sets(self):
        old = torch.tensor([[1.,.7],[.2,.8]],dtype=torch.double)
        new = torch.tensor([[0.,.7,1.],[.2,.8,-1.]],dtype=torch.double)
        self.assertEqual(audit.check_gate(old,new,self.parents),0.)
        new[0,1] -= .02
        with self.assertRaises(AssertionError):
            audit.check_gate(old,new,self.parents)
        with self.assertRaises(ValueError):
            audit.check_gate(old,new,self.parents.roll(1))

    def test_induced_graph_does_not_bridge_excluded_samples(self):
        graph = csr_matrix([[0,1,0],[0,0,1],[0,0,0]])
        self.assertEqual(audit.components(graph,torch.tensor([True,False,True])),(2,1))
        self.assertEqual(audit.components(graph,torch.ones(3,dtype=torch.bool)),(1,3))
        self.assertEqual(audit.components(graph,torch.zeros(3,dtype=torch.bool)),(0,0))

    def test_split_and_parent_handoffs(self):
        old = {(0,4,0,1):True}
        edges = [dict(path=0,index=3,src=0,dst=2,both=.06),
                 dict(path=0,index=4,src=2,dst=1,both=.04)]
        _,r = audit.edge_counts(edges,self.parents,old)
        self.assertEqual((r['parent_switches'],r['parent_fail'],r['parent_rescued']),(1,0,1))
        self.assertEqual((r['child_switches'],r['child_fail']),(1,1))
        with self.assertRaises(ValueError):
            audit.edge_counts(edges[:1],self.parents,old)

    def test_duplicate_child_hits_and_retry_are_distinct(self):
        a = dict(distance=.13,both_top=0,u=.5,v=.3)
        b = dict(a,distance=.07,both_top=1)
        ref = [{(0,5):b,(3,8):b},{}]
        children = [{(0,5):a},{(0,5):b},{(0,5):b}]
        with patch.object(audit,'roots',return_value=[((3,8),b)]):
            r = audit.paired(None,torch.zeros(1),1.,self.parents,children,ref)
        self.assertEqual((r['top'],r['hermite'],r['distance'],r['top_distance']),(2,2,.13,.07))
        self.assertEqual((r['over10'],r['top_over10']),(1,0))
        self.assertEqual((r['top_new'],r['top_lost'],r['top_kept'],r['top_recovered']),(1,1,1,1))
        self.assertEqual((r['top_recovered_over10'],r['top_recovered_max']),(0,.07))
        with patch.object(audit,'roots',return_value=[((3,8),dict(a,both_top=1)),((3,8),b)]):
            r = audit.paired(None,torch.zeros(1),1.,self.parents,children,ref)
        self.assertEqual((r['top_recovered'],r['top_recovered_over10'],r['top_recovered_max']),(1,1,.13))

    def test_physical_pairs_need_both_accurate_distinct_winners(self):
        scores = torch.tensor([[1.,0.,-1.],[-1.,0.,1.],[1.,0.,.9],[.7,0.,1.],
                               [1.,0.,-1.],[-1.,0.,1.],[1.,0.,-1.],[1.,0.,-1.]])
        errors = torch.zeros_like(scores)
        errors[5,2] = .06
        source = torch.zeros(4,dtype=torch.long)
        forced = torch.tensor([True,False,True,False])
        counts = audit.resolution(scores,errors,self.parents,source,forced)
        self.assertEqual((counts['original'],counts['distinct'],counts['accurate']),(4,3,3))
        self.assertEqual((counts['shared'],counts['rescued'],counts['isolated']),(2,2,1))
        self.assertEqual((counts['forced_original'],counts['forced_rescued']),(2,1))
        scores[0,1] = 2.
        with self.assertRaises(ValueError):
            audit.resolution(scores,errors,self.parents,source,forced)
