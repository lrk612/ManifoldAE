from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from echo_coverage import support


class CoverageTest(unittest.TestCase):
    def test_not_all_decodable_pairs_are_in_the_overlap(self):
        scores = torch.tensor([[1.,.6],[.8,1.],[1.,.5],[.7,1.]])
        err = torch.full_like(scores,.03)
        err[-1,0] = .09
        s = support(scores,err)
        self.assertEqual((s['covered'],s['double_ok'],s['overlap']),(4,2,3))
        self.assertEqual((s['safe'],s['both_ok'],s['inside'],s['switches']),(1,2,1,3))
        self.assertEqual(s['worst_left'],2)

    def test_no_transitions(self):
        scores = torch.tensor([[1.,.9],[1.,0.]])
        err = torch.tensor([[.8,.04],[.8,.03]])
        s = support(scores,err)
        self.assertEqual((s['covered'],s['unavailable'],s['failed']),(1,0,2))
        self.assertEqual((s['safe'],s['both_ok'],s['worst_error']),(0,0,None))
