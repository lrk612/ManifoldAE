"""Linear chart examples for the crossing and coverage diagnostics."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from corridor_eval import coverage
    from corridor_probe import evaluate,tangent


class CorridorProbeTests(unittest.TestCase):
    def setUp(self):
        self.z = torch.zeros(2,2,dtype=torch.double)
        self.w = self.z.new_tensor([[1,0,-1],[0,8,0]])
        self.v = self.z.new_tensor([[[1,0,1],[0,2,0]],[[0,3,4],[0,1,0]]])

    def test_projection_uses_the_plane_not_decoder_scaling(self):
        # Nonorthogonal columns span the plane x=z.
        matrix = self.z.new_tensor([[2,0,2],[1,3,1]])
        chord,_ = tangent(lambda z:z@matrix,self.z,self.w,self.v)
        torch.testing.assert_close(chord,self.z.new_tensor([0,1]))

    def test_velocity_uses_weaker_endpoint_in_either_order(self):
        def decode(z):
            return torch.cat([z,torch.zeros_like(z[:,:1])],1)
        for v in (self.v,self.v.flip(1)):
            _,speed = tangent(decode,self.z,self.w,v)
            torch.testing.assert_close(speed,self.z.new_tensor([2**-.5,.6]))

    def test_rank_deficiency_and_undefined_directions(self):
        with self.assertRaisesRegex(ValueError,'regular decoder'):
            tangent(lambda z:z[:,:1].expand(-1,3),self.z,self.w,self.v)
        with self.assertRaisesRegex(ValueError,'Undefined direction'):
            tangent(lambda z:torch.cat([z,z[:,:1]],1),self.z,self.w,self.v*0)

    def test_coverage_distinguishes_members_winners_and_missing_points(self):
        # Row 0 has an accurate alternative. In row 1 the accurate alternative
        # is exactly at the excluded margin. Row 2 has only a bad secondary.
        scores = self.z.new_tensor([[1,.75],[1,.5],[.8,1]])
        errors = self.z.new_tensor([[.08,.02],[.1,0],[.3,.04]])
        def expert(k):
            return lambda h:(h+errors[h[:,0].long(),k,None]/2,)
        net = SimpleNamespace(
            autoencoder=SimpleNamespace(encode=lambda x,t:(x/t).round(),decode=lambda h:h),
            moe=SimpleNamespace(gate=lambda h:scores[h[:,0].long()],experts=[expert(0),expert(1)]))
        points = torch.arange(3,dtype=torch.double)[:,None].repeat(171,1)
        row = coverage(net,points,2.)
        self.assertEqual(row['uncovered'],171)
        self.assertEqual(row['bad_top'],342)
        self.assertEqual(row['bad_member'],513)
        self.assertAlmostEqual(row['worst_member'],.3)
        self.assertAlmostEqual(row['worst_top'],.1)

    def test_gains_use_each_original_chord_but_code_uses_raw_distance(self):
        class Net:
            def __call__(self,x,t):
                return (.25*x/t,)
        net = Net()
        net.autoencoder = SimpleNamespace(encode=lambda x,t:2*x/t,decode=lambda h:h/2)
        phase = SimpleNamespace(encode=lambda x,t:4*x/t,decode=lambda h:h/8)
        expert = SimpleNamespace(encoder=lambda h:h[:,:2],
                                 decoder=lambda z:torch.cat([z,torch.zeros_like(z[:,:1])],1))
        net.moe = SimpleNamespace(gate=lambda h:torch.stack([1-h[:,0],h[:,0]],1),experts=[expert])
        x = self.z.new_tensor([[3,0,4],[0,0,0],[0,2,0],[0,0,0]])
        row = evaluate(net,phase,0,x,self.v.flatten(0,1),(.25,.5))
        for key,val in dict(hidden0=1,hidden=1,p1=.5,global_gain=1,soft_gain=.25).items():
            torch.testing.assert_close(row[key],self.z.new_full((2,),val))
        torch.testing.assert_close(row['coord'],self.z.new_tensor([6,4]))
        torch.testing.assert_close(row['decoded'],self.z.new_tensor([.6,1]))
        self.assertEqual(row['both_top'].tolist(),[False,True])


if __name__=='__main__':
    unittest.main()
