"""Check the normal field equations without using the fitted decoder."""
from pathlib import Path
import sys
from unittest.mock import patch
import unittest

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from compact_model import features
    from normal_field import equations,fit
    from projection_noise import evaluate


class TestNormalField(unittest.TestCase):
    def test_dense_derivative_equations(self):
        rng = torch.Generator().manual_seed(51)
        def rand(*shape):
            return torch.randn(*shape,dtype=torch.double,generator=rng)
        x,omega = rand(23,7),rand(7,12)
        b = torch.linalg.qr(rand(23,7,3)).Q
        r = rand(23).abs()
        a = features(x,omega)
        J = torch.vmap(torch.func.jacfwd(lambda v:features(v[None],omega)[0]))(x)
        target = torch.eye(7)-b@b.mT
        w = (r*.25).square()[:,None,None]/3
        G,H = equations(x,b,r,omega)
        torch.testing.assert_close(G,a.T@a+(w*(J@J.mT)).sum(0))
        torch.testing.assert_close(H,(w*(J@target)).sum(0))
        # Basis signs and permutations must not change the field.
        q,h = equations(x,-b.flip(2),r,omega)
        torch.testing.assert_close(G,q)
        torch.testing.assert_close(H,h)

    def test_noise_reference_and_circle(self):
        def pair(offset):
            t = (torch.arange(256,dtype=torch.double)+offset)*torch.pi/128
            return torch.stack((t.cos(),t.sin()),1),torch.stack((-t.sin(),t.cos()),1)[:,:,None]
        x,b = pair(0.)
        y,a = pair(.5)
        model = fit(x,b,x.new_full((256,),.25),1,width=96)
        ref = evaluate(nn.Identity(),y,a,y,.001*y)
        self.assertAlmostEqual(ref['normal'],1.)
        self.assertAlmostEqual(ref['after'],.001)
        self.assertEqual(ref['tangent'],0)
        score = evaluate(model,y,a,y,.001*y)
        self.assertLess(score['normal'],1.e-4)
        self.assertLess(score['tangent'],1.e-4)
        self.assertLess(score['clean'],1.e-5)
        self.assertLess(score['after'],ref['after']/100)

    def test_bad_radii(self):
        x = torch.ones(3,2)
        for value in (0.,float('inf'),float('nan')):
            with self.assertRaises(ValueError):
                fit(x,x[:,:,None],x.new_full((3,),value),1)
