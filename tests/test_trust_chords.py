"""Frame-only chord proposals and exact edge-pair attribution."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import trust_chords as tc
    from trust_report import chords


class ChordTests(unittest.TestCase):
    def test_blind_detector_needs_no_root_positions(self):
        # Four separate paths. Time-edge indices differ from their left frame indices.
        obs = torch.tensor([[-1.,0.],[1.,0.],[2.,3.],[4.,3.],[0.,-1.],[0.,1.],
                            [.5,-1.],[.5,1.]],dtype=torch.double)
        domain = obs.new_ones(8,1)
        domain[2:4] = -1.
        domain[-1] = -1.
        net = SimpleNamespace(moe=SimpleNamespace(experts=[SimpleNamespace(encoder=lambda h:h)]))
        with patch.object(tc,'encode',lambda net,x:x),patch.object(tc,'margins',lambda net,h:domain):
            (result,) = tc.blind(net,(obs,torch.arange(0,8,2),None))
        pair,both = result
        self.assertEqual(pair.tolist(),[[0,2],[0,3]])
        self.assertEqual(both.tolist(),[True,False])

    def test_duplicate_roots_are_not_duplicate_proposals(self):
        pair = torch.tensor([[0,3],[3,0],[1,3],[1,4]])
        proposals = torch.tensor([[0,3],[2,4],[3,1],[1,3]])
        both = torch.tensor([True,True,False,False])
        first,second = tc.match(pair,proposals,both,5)
        self.assertEqual(first,dict(rule='both',roots=4,pairs=3,proposed=2,found=1,detected=2))
        self.assertEqual(second,dict(rule='either',roots=4,pairs=3,proposed=3,found=2,detected=3))
        with self.assertRaises(ValueError):
            list(tc.match(pair,proposals,both,4))

    def test_subset_and_population(self):
        ref = [dict(split='a',expert='0',tag='project',roots='3')]
        data = [dict(split='a',expert='0',rule=t,roots='3',pairs='2',proposed='2',found='1',detected='2')
                for t in ('both','either')]
        self.assertEqual(list(chords(data,ref,['a'],1))[0]['found'],1)
        for field,value in [('roots','4'),('pairs','1'),('detected','3'),('detected','1'),('found','3')]:
            bad = [data[0],dict(data[1],**{field:value})]
            with self.assertRaises(ValueError):
                list(chords(bad,ref,['a'],1))


if __name__=='__main__':
    unittest.main()
