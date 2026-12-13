"""Projection fidelity, fixed storage and differentiation of the quartic encoder."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from poly_encoder import fit_encoder,restore_encoder


def helix(t):
    x = torch.stack((t.cos(),t.sin(),.001*t),1)
    return x,torch.stack((t,.1*t.square()),1)


def circle(t):
    x = torch.stack((t.cos(),t.sin()),1)
    return x,torch.stack((t.sin(),t.cos(),(2*t).sin()),1)


class PolyEncoderTests(unittest.TestCase):
    def test_nearby_turns_preserve_order_on_unseen_points(self):
        # Adjacent coils are five times closer than consecutive samples.
        t = torch.linspace(0,6*torch.pi,601,dtype=torch.double)
        enc = fit_encoder(*helix(t),True,32)
        x,h = helix(t[:-1]+.01)
        y = enc(x,torch.zeros_like(x[:,:1]))
        self.assertTrue((y[:,0].diff()>0).all())
        torch.testing.assert_close(y,h,atol=3.e-4,rtol=0)

    def test_shuffled_loop_and_restore(self):
        t = torch.arange(512,dtype=torch.double)*(torch.pi/256)
        perm = torch.randperm(len(t),generator=torch.Generator().manual_seed(17))
        enc = fit_encoder(*circle(t[perm]),False,32)
        x,h = circle(t+.005)
        s = torch.zeros_like(x[:,:1])
        y = enc(x,s)
        torch.testing.assert_close(y,h,atol=1.e-4,rtol=0)
        state = enc.state_dict()
        self.assertEqual(sum(v.numel() for v in state.values()),32*5*(2+3)+1)
        copy = restore_encoder(state)
        torch.testing.assert_close(copy(x,s),y)
        if torch.cuda.is_available():
            torch.testing.assert_close(copy.cuda()(x.cuda(),s.cuda()).cpu(),y)

    def test_noise_and_observation_jvp(self):
        t = torch.linspace(0,6*torch.pi,601,dtype=torch.double)
        enc = fit_encoder(*helix(t),True,32)
        x,_ = helix(t[25:29]+.01)
        sigma = x.new_tensor([[.02],[.03],[.06],[.07]])
        dx,ds = x.flip(1),2*sigma
        _,jvp = torch.func.jvp(enc,(x,sigma),(dx,ds))
        eps = 1.e-6
        diff = (enc(x+eps*dx,sigma+eps*ds)-enc(x-eps*dx,sigma-eps*ds))/(2*eps)
        torch.testing.assert_close(jvp,diff,atol=1.e-6,rtol=1.e-6)


if __name__=='__main__':
    unittest.main()
