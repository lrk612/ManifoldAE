"""Check trajectory packing and latent polyline intersections independently."""
from itertools import combinations,product
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from arc_search import candidates,pack


def brute_force(ids,z):
    """Solve every pair of line equations without spatial or block filtering."""
    parts = z.size(1)-1
    all_rows = [(i,j,a,b) for i,j in combinations(range(len(ids)),2)
                if abs(int(ids[i]-ids[j]))>1 for a,b in product(range(parts),repeat=2)]
    i,j,a,b = torch.tensor(all_rows).T
    left,right = z[i,a],z[j,b]
    matrix = torch.stack((z[i,a+1]-left,right-z[j,b+1]),2)
    # Random controls are separated from singular and endpoint cases.
    uv = torch.linalg.solve(matrix,(right-left)[:,:,None]).squeeze(2)
    keep = ((uv>0)&(uv<1)).all(1)
    t = (uv+torch.stack((a,b),1))/parts
    return sorted((int(i[k]),int(j[k]),*t[k].tolist()) for k in torch.where(keep)[0])


class ArcSearchTests(unittest.TestCase):
    def test_pack_boundaries_and_one_sided_velocities(self):
        tracks = [torch.tensor([[[0.,1.],[1.,4.],[4.,5.]],[[20.,0.],[25.,1.],[31.,9.]]]),
                  torch.tensor([[[100.,1.],[99.,1.],[101.,0.],[109.,2.]]])]
        points,ids,data = pack(tracks)
        torch.testing.assert_close(points,torch.cat([x.flatten(0,1) for x in tracks]))
        torch.testing.assert_close(ids,torch.tensor([0,1,3,4,6,7,8]))
        x,y,u,v = data
        torch.testing.assert_close(x,points[ids])
        torch.testing.assert_close(y,points[ids+1])
        torch.testing.assert_close(u,torch.tensor([[1.,3.],[2.,2.],[5.,1.],[5.5,4.5],
                                                   [-1.,0.],[.5,-.5],[5.,.5]]))
        torch.testing.assert_close(v,torch.tensor([[2.,2.],[3.,1.],[5.5,4.5],[6.,8.],
                                                   [.5,-.5],[5.,.5],[8.,2.]]))

    def test_distinct_runs_and_subsegment_parameters(self):
        # Consecutive edge rows, but different runs. Crossing uses the second
        # half of edge zero and the first quarter of edge one.
        z = torch.tensor([[[0.,0.],[2.,0.],[4.,0.]],[[3.,-1.],[3.,3.],[3.,7.]]],
                         dtype=torch.double)
        _,ids,_ = pack([z[:,[0,2]]])
        pairs,t = candidates(ids,z,block=1)
        torch.testing.assert_close(pairs,torch.tensor([[0,1]]))
        torch.testing.assert_close(t,z.new_tensor([[.75,.125]]))

    def test_shared_endpoint_and_nontransverse_exclusions(self):
        # These adjacent edges intersect even away from their common vertex.
        z = torch.tensor([[[0.,0.],[2.,0.],[3.,0.]],[[3.,0.],[1.,1.],[1.,-1.]]],
                         dtype=torch.double)
        for ids,codes in [(torch.tensor([0,1]),z),
                          (torch.tensor([0,2,4,6]),z.new_tensor(
                              [[[0.,0.],[4.,0.]],[[2.,0.],[6.,0.]],
                               [[2.,1.],[6.,1.]],[[1.,0.],[1.,0.]]]))]:
            pairs,t = candidates(ids,codes,block=1)
            self.assertEqual(tuple(pairs.shape),(0,2))
            self.assertEqual(tuple(t.shape),(0,2))

    def test_internal_knot_hit_and_reversal(self):
        ids = torch.tensor([3,11])
        z = torch.tensor([[[0.,0.],[2.,0.],[4.,0.]],[[2.,-1.],[2.,1.],[2.,3.]]],
                         dtype=torch.double)
        for codes,expected in ((z,[.5,.25]),(z.flip(1),[.5,.75])):
            pairs,t = candidates(ids,codes)
            self.assertGreater(len(pairs),0)
            torch.testing.assert_close(pairs,torch.tensor([[0,1]]).expand(len(pairs),2))
            # Both adjacent subsegments may report the same transverse crossing.
            torch.testing.assert_close(t,z.new_tensor(expected).expand(len(pairs),2))

    def test_random_all_crossings_match_dense_solve(self):
        g = torch.Generator().manual_seed(717)
        for parts in (1,2,4):
            x = torch.randn(3,6,2,generator=g,dtype=torch.double)
            points,ids,_ = pack([x])
            middle = torch.randn(len(ids),parts-1,2,generator=g,dtype=x.dtype)
            z = torch.cat([points[ids,None],middle,points[ids+1,None]],1)
            expected = brute_force(ids,z)
            self.assertTrue(any(i<5<=j for i,j,_,_ in expected))
            for block in (1,4,256):
                pairs,t = candidates(ids,z,block=block)
                self.assertEqual(tuple(pairs.shape),(len(expected),2))
                self.assertEqual(tuple(t.shape),tuple(pairs.shape))
                actual = sorted((*pair,*time) for pair,time in zip(pairs.tolist(),t.tolist()))
                torch.testing.assert_close(z.new_tensor(actual),z.new_tensor(expected),
                                           atol=1.e-11,rtol=1.e-11)


if __name__=='__main__':
    unittest.main()
