"""Check blind arc proposals with known projected crossings in three dimensions."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import jet_detect as detect


def model():
    # Cancel the input scaling in verify.encode. Both charts forget height.
    experts = [SimpleNamespace(encoder=lambda h:h[:,:2]) for _ in range(2)]
    gate = lambda h:torch.stack([h[:,2],-h[:,2]],1)
    return SimpleNamespace(autoencoder=SimpleNamespace(encode=lambda x,s:x/s),
                           moe=SimpleNamespace(experts=experts,gate=gate))


def curved():
    # Shared endpoint at (1,0,2). The two planar projections also cross at t=.5.
    return torch.tensor([[[0.,0.,1.],[1.,0.,1.],[0.,0.,0.]],
                         [[1.,0.,2.],[-1.,-.5,1.],[0.,1.,0.]]],dtype=torch.double)


class JetDetectTests(unittest.TestCase):
    def test_positions_follow_pair_order_including_closed_endpoints(self):
        coef = curved()
        pair = torch.tensor([[1,0],[0,1]])
        t = coef.new_tensor([[.25,.75],[0.,1.]])
        expected = coef.new_tensor([[.75,-.0625,2.25],[.75,0.,1.75],[0.,0.,1.],[0.,.5,3.]])
        torch.testing.assert_close(detect.positions(coef,pair,t),expected)
        self.assertEqual(detect.positions(coef,pair[:0],t[:0]).shape,(0,3))
        for edge,time in [(-1,.25),(2,.25),(1,-.01),(1,1.01),(1,float('nan'))]:
            with self.subTest(edge=edge,time=time),self.assertRaises(ValueError):
                detect.positions(coef,torch.tensor([[edge,0]]),coef.new_tensor([[time,.5]]))

    def test_adjacent_edges_excluded_but_separate_runs_keep_one_knot_hit(self):
        coef = curved()
        ends = torch.stack([coef[:,0],coef.sum(1)],dim=1)
        joined = torch.cat([ends[0],ends[1,1:]])[None]
        for v,n in [(joined,0),(ends,1)]:
            rows = list(detect.search(model(),detect.pack([v]),coef,4,1.))
            self.assertEqual([(k,len(pair)) for k,pair,t in rows],[(0,n),(1,0)])
            if n:
                torch.testing.assert_close(rows[0][1],torch.tensor([[0,1]]))
                torch.testing.assert_close(rows[0][2],coef.new_tensor([[.5,.5]]))

    def test_domain_rechecked_on_both_sides_and_equal_states_rejected(self):
        # Edge 0 is outside the buffer, 3 lands on the chart boundary at .5,
        # 4 gives the same observation as edge 1. Only edge 2 is a valid partner.
        v = torch.tensor([[[0.,-.25,-1.],[0.,.75,-1.]],
                          [[-.5,0.,1.],[.5,0.,1.]],
                          [[0.,-.25,2.],[0.,.75,2.]],
                          [[0.,-.5,-1.],[0.,.5,.5]],
                          [[0.,-.25,1.],[0.,.75,1.]]],dtype=torch.double)
        packed = detect.pack([v])
        coef = detect.stencil(*packed[:2],1)
        with patch.object(detect,'candidates',wraps=detect.candidates) as screen:
            first,second = detect.search(model(),packed,coef,1,1.)
        torch.testing.assert_close(screen.call_args_list[0].args[0],torch.tensor([2,4,6,8]))
        torch.testing.assert_close(first[1],torch.tensor([[1,2]]))
        torch.testing.assert_close(first[2],v.new_tensor([[.5,.25]]))
        self.assertEqual(second[1].shape,(0,2))
        self.assertEqual(second[2].shape,(0,2))

    def test_endpoint_exclusion_and_scaled_observation_distance(self):
        for x,unit,n in [(0.,1.,0),(1.,1.,0),(.25,1.e-6,0),(.25,1.e-4,1)]:
            v = torch.tensor([[[0.,0.,1.],[1.,0.,1.]],
                              [[x,-1.,2.],[x,1.,2.]]],dtype=torch.double)
            packed = detect.pack([v])
            _,pair,t = next(detect.search(model(),packed,detect.stencil(*packed[:2],1),1,unit))
            self.assertEqual((pair.shape,t.shape),((n,2),(n,2)))

    def test_blind_all_methods_use_observed_runs_and_edge_rows(self):
        t = torch.arange(6,dtype=torch.double)
        v = torch.stack([torch.stack([t-2.3125,t*0,t*0+1],1),
                         torch.stack([t*0,t-3.625,t*0+2],1)])
        rows = list(detect.blind(model(),v,1.))
        expected = {(name,p,k) for name in ('line','hermite','cubic','quintic')
                    for p in ((1,8) if name=='line' else (4,8,16)) for k in range(2)}
        self.assertCountEqual([key for key,_ in rows],expected)
        for key,(pair,times) in rows:
            with self.subTest(key=key):
                n = int(key[2]==0)
                torch.testing.assert_close(pair,torch.tensor([[2,8]])[:n])
                torch.testing.assert_close(times,v.new_tensor([[.3125,.625]])[:n])


if __name__=='__main__':
    unittest.main()
