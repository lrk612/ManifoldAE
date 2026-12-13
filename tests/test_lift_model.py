"""Check the decoder correction independently of any dataset or checkpoint."""
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from chart_step import Updated
    from core.model import MoE_BottleneckNet
    from core.phase2 import sampling_prediction
    from lift_model import design,fit,normal_part
    from pilot import smooth
    from step_eval import explicit,same_cover


class LiftTests(unittest.TestCase):
    def test_normal_projection_including_deficient_frames(self):
        T = torch.tensor([[[1,0],[1,0],[0,1]],[[1,2],[1,2],[0,0]],
                          [[0,0],[0,0],[0,0]]],dtype=torch.double)
        r = T.new_tensor([[3,1,7]]).expand(3,-1)
        n = normal_part(T,r)
        torch.testing.assert_close(n,T.new_tensor([[1,-1,0],[1,-1,7],[3,1,7]]))
        torch.testing.assert_close(normal_part(T,n),n)

    def test_design_and_directional_derivative(self):
        f = torch.tensor([[1.,0.],[-.5,1.],[12.,20.]],dtype=torch.double)
        c = f.new_tensor([[1.,0.],[1.,1.],[0.,0.]])
        w = f.new_tensor([.8,.5,1.3])
        v = f.new_tensor([[1.,-.2],[.2,.3],[.1,.1]])
        y,dy = torch.func.jvp(lambda x: design(x,c,w),(f,),(v,))
        delta = f[:,None]-c
        k = torch.exp(-delta.square().sum(2)/(2*w.square()))
        dk = -k*(delta*v[:,None]).sum(2)/w.square()
        den = .05+k.sum(1,keepdim=True)
        torch.testing.assert_close(y,k/den)
        torch.testing.assert_close(dy,(dk-y*dk.sum(1,keepdim=True))/den)

    @torch.no_grad()
    def test_fixed_coordinates_and_stage_specific_decode(self):
        self.addCleanup(torch.random.set_rng_state,torch.random.get_rng_state())
        torch.default_generator.manual_seed(71)
        net = smooth(MoE_BottleneckNet(4,6,intrinsic_dim=2,n_experts=3),6.).eval()
        train,x = torch.randn(41,4),torch.randn(13,4)
        ref = Updated(net,train).eval().requires_grad_(False)
        ref.moe.experts[0].encoder.strength = .5
        models,_ = fit(copy.deepcopy(ref),train,count=9)
        self.assertEqual(set(models),{'base','full','normal'})
        self.assertLess(max(same_cover(models,x,.4).values()),5.e-5)
        t = x.new_full((len(x),1),.2)
        h = ref.autoencoder.encode(.99*x,t.new_full(t.shape,.99))
        for key,model in models.items():
            with self.subTest(mode=key):
                early,p = sampling_prediction(model,x,t,.4)
                self.assertIsNone(p)
                torch.testing.assert_close(early,ref.autoencoder(x,t))
                torch.testing.assert_close(model.moe.state_dict(),ref.moe.state_dict())
                for a,b in zip(model.moe.experts,ref.moe.experts):
                    self.assertEqual(a.encoder.strength,b.encoder.strength)
                    torch.testing.assert_close(a(h),b(h))
                self.assertLess(explicit(model,x,.4),5.e-5)
                f = model.moe.expert_outputs(h)[0].flatten(0,1)
                delta = model.autoencoder.decode(f)-ref.autoencoder.decode(f)
                if key=='base':
                    torch.testing.assert_close(delta,torch.zeros_like(delta))
                else:
                    self.assertGreater(float(delta.abs().max()),1.e-6)


if __name__=='__main__':
    unittest.main()
