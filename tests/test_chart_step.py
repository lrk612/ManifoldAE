"""Decoder differentials and damped corrections in intrinsic coordinates."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from chart_step import decode_frame,step


class ChartStepTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.random.set_rng_state,torch.random.get_rng_state())
        torch.default_generator.manual_seed(37)

    def decoders(self,d):
        private = nn.Sequential(nn.Linear(d,8),nn.Softplus(beta=2.,threshold=1.),nn.Linear(8,5))
        shared = nn.Sequential(nn.Linear(5,9),nn.Softplus(beta=3.),nn.Linear(9,7),
                               nn.Softplus(beta=1.5),nn.Linear(7,6))
        return private.double(),shared.double()

    @torch.no_grad()
    def test_frame_matches_decoder_in_both_inference_modes(self):
        for d in (1,2,3):
            private,shared = self.decoders(d)
            z = torch.randn(11,d,dtype=torch.double)
            # Exercise both sides of Softplus's linear cutoff.
            private[0].bias[:2] = z.new_tensor([1.,-1.])
            z[0].zero_()
            def decode(u):
                return shared(private(u))
            basis = torch.eye(d,dtype=z.dtype)
            frame = torch.stack([torch.func.jvp(decode,(z,),(v.expand_as(z),))[1]
                                 for v in basis],2)
            expected = decode(z)
            for mode in (torch.no_grad,torch.inference_mode):
                with self.subTest(d=d,mode=mode),mode():
                    y,t = decode_frame(private,shared,z)
                    torch.testing.assert_close(y,expected)
                    torch.testing.assert_close(t,frame,rtol=1.e-10,atol=1.e-12)

    def test_damping_rank_deficiency_and_displacement_limit(self):
        for d in (1,2,3):
            t = torch.randn(7,6,d,dtype=torch.double)
            t[0].zero_()
            if d>1:
                t[1,:,-1] = t[1,:,0]
            t[2] *= 1.e-6
            r = torch.randn(7,6,dtype=t.dtype)
            r[3].zero_()
            r[-1] *= 1.e5
            radius = t.new_tensor(2.7)
            # Solve each regularized least-squares problem independently.
            expected = []
            for a,b in zip(t,r):
                ridge = .01*a.square().sum()/d+1.e-12
                design = torch.cat([a,ridge.sqrt()*torch.eye(d,dtype=t.dtype)])
                v = torch.linalg.lstsq(design,torch.cat([b,b.new_zeros(d)])).solution
                expected.append(v/torch.sqrt(1.+(a@v).square().sum()/(.05*radius)**2))
            for mode in (torch.no_grad,torch.inference_mode):
                with self.subTest(d=d,mode=mode),mode():
                    dz = step(t,r,radius)
                    torch.testing.assert_close(dz,torch.stack(expected),rtol=1.e-9,atol=1.e-10)
                    moved = (t@dz[...,None]).squeeze(2).norm(dim=1)
                    self.assertTrue((moved<=.05*radius).all())
                    self.assertAlmostEqual(float(moved[-1]),float(.05*radius),places=8)
                    torch.testing.assert_close(dz[[0,3]],t.new_zeros(2,d))

    @torch.no_grad()
    def test_derivative_through_frame_and_update(self):
        private,shared = self.decoders(2)
        z = torch.randn(7,2,dtype=torch.double)
        v = torch.randn_like(z)
        target = shared(private(z))+.05*torch.randn(7,6,dtype=z.dtype)
        def update(u):
            y,t = decode_frame(private,shared,u)
            return step(t,target-y,u.new_tensor(1.4))
        _,diff = torch.func.jvp(update,(z,),(v,))
        eps = 1.e-5
        numeric = (update(z+eps*v)-update(z-eps*v))/(2*eps)
        self.assertGreater(float(numeric.norm()),.1)
        torch.testing.assert_close(diff,numeric,rtol=1.e-5,atol=1.e-7)


if __name__=='__main__':
    unittest.main()
