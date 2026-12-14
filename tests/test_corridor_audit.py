"""Check crossing counts and score gaps independently of the intersection search."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from arc_search import pack
    from corridor_audit import describe,gap,track_ids


class CorridorAuditTests(unittest.TestCase):
    def test_gap_uses_best_other_expert_at_easier_endpoint(self):
        scores = torch.tensor([[[8.,1.,2.],[5.,2.,0.]],[[2.,2.,0.],[1.,3.,2.]],
                               [[0.,1.,.5],[2.,1.,4.]],[[0.,2.,3.],[3.,0.,1.]]])
        labels = torch.tensor([0,1,2,0])
        self.assertEqual(gap(scores,labels).tolist(),[3.5,.5,0.,-2.5])
        self.assertEqual(gap(scores.flip(1),labels).tolist(),[3.5,.5,0.,-2.5])
        with self.assertRaises(ValueError):
            gap(scores[:,:1],labels)

    def test_track_offsets_count_trajectories_not_frames(self):
        runs = [torch.zeros(2,3,1),torch.zeros(1,2,1),torch.zeros(2,2,1)]
        self.assertEqual(track_ids(runs).tolist(),[0,0,0,1,1,1,2,2,3,3,4,4])

    def setUp(self):
        self.runs = [torch.tensor(v,dtype=torch.double).view(1,-1,1)
                     for v in ([4.,1.,3.,-.25,1.],[-.25,-.5,-1.,2.])]
        self.net = SimpleNamespace(
            autoencoder=SimpleNamespace(encode=lambda x,t:x/t),
            moe=SimpleNamespace(gate=lambda h:torch.cat([h,torch.zeros_like(h)],1)))

    def summary(self,*charts):
        # Each pair uses the left endpoints of two Hermite edges.
        cache = [(torch.tensor(a,dtype=torch.long).reshape(-1,2),torch.zeros(len(a),2))
                 for a in charts]
        return describe(self.net,pack(self.runs),cache,.05,track_ids(self.runs))

    def test_shared_edges_across_runs_and_open_boundary(self):
        # Edge 4 starts the second run. Pair (1,5) is on the excluded boundary of chart 0.
        r = self.summary([[0,2],[0,4],[1,5]],[[3,5]])
        expected = dict(n=9,K=2,used=2,shared=2,changes=3,active=3,owned=2,locked=1,
                        far=1,above=3,cross=2,edges=5,runs=2,top=2)
        self.assertEqual({k:r[k] for k in expected},expected)
        self.assertAlmostEqual(r['sep50'],.05)
        self.assertAlmostEqual(r['worst'],.2125)
        self.assertAlmostEqual(r['gap50'],.75)

    def test_no_candidates_or_no_active_candidates(self):
        for first in ([],[[1,5]]):
            r = self.summary(first,[])
            self.assertEqual(r['changes'],3)
            for key in ('active','owned','locked','far','above','cross','top','edges','runs',
                        'sep50','sep90','worst','gap50','gap90'):
                self.assertEqual(r[key],0,key)


if __name__=='__main__':
    unittest.main()
