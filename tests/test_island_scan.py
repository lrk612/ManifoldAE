"""Graph diagnostics keep original point identities fixed."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
from scipy.sparse import csr_matrix

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import island_scan as scan


class IslandScan(unittest.TestCase):
    def test_mask_does_not_bridge(self):
        x = torch.arange(6,dtype=torch.double).reshape(-1,1)
        graph = dict(scan.graphs(x,(2,)))[2]
        labels,sizes = scan.components(graph,[True,True,False,False,True,True])
        np.testing.assert_array_equal(labels,[0,0,-1,-1,1,1])
        np.testing.assert_array_equal(sizes,[2,2])

    def test_retained_is_not_necessarily_largest(self):
        ref = np.array([0,0,0,1,1,-1,2])
        labels = np.array([1,1,0,0,0,-1,1,0,0])
        stats = scan.compare(labels,np.array([5,3]),ref)
        self.assertEqual([stats[k] for k in ('original','retained','outside','joined')],[3,2,3,1])
        labels[5] = 0
        with self.assertRaises(ValueError):
            scan.compare(labels,np.array([6,3]),ref)

    def test_empty(self):
        labels,sizes = scan.components(csr_matrix((3,3)),[False]*3)
        self.assertEqual(set(scan.compare(labels,sizes,labels).values()),{0})
