"""Check directional noise penalties against explicit noisy tangent samples."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from chart_direction import penalty,split_noise,tangent


class ChartDirectionTests(unittest.TestCase):
    def test_orthogonal_split_and_matched_whitened_energy(self):
        Q = torch.eye(3,dtype=torch.double)[:2].expand(2,-1,-1)
        J = Q.new_zeros(2,2,3)
        J[0] = Q.new_tensor([[1.,0.,0.],[0.,2.,3.]])
        white = Q.new_tensor([[3.,0.],[1.,1.]])
        S,T,along,f = split_noise(J,Q,white)
        torch.testing.assert_close(along@(J-along).mT,torch.zeros_like(S))
        torch.testing.assert_close(S+T,J@J.mT)
        torch.testing.assert_close(S[0],Q.new_tensor([1.,4.]).diag())
        torch.testing.assert_close(T[0],Q.new_tensor([0.,9.]).diag())
        # The whitened tangent and normal energies are 17 and 18, raw 5 and 9.
        torch.testing.assert_close(f,Q.new_tensor([18./35.,0.]))
        def energy(A):
            return (white.T@A@white).diagonal(dim1=-2,dim2=-1).sum(-1)
        torch.testing.assert_close(energy(f[:,None,None]*(S+T)),energy(T))

    def test_unresolved_plane_rejected(self):
        x = torch.arange(6,dtype=torch.double)[:,None]
        with self.assertRaises(ValueError):
            tangent(torch.cat((x,2*x,3*x),1),2)
        with self.assertRaises(ValueError):
            tangent(torch.eye(2,dtype=x.dtype),2)

    def test_gradients_against_symmetric_noise_samples(self):
        # Small tilted plane with noise comparable to the clean spread.
        uv = torch.randn(12,2,dtype=torch.double,generator=torch.Generator().manual_seed(31))/100
        x = torch.stack((uv[:,0],uv[:,0],uv[:,1]),1)+uv.new_tensor([1.,0.,2.])
        P = x.new_tensor([[.5,.5,0.],[.5,.5,0.],[0.,0.,1.]])
        Q,_ = tangent(x,2)
        torch.testing.assert_close(Q.mT@Q,P.expand(len(x),-1,-1))
        E = x.new_tensor([[1.,.5],[-.3,.4],[.1,1.]])
        D = x.new_tensor([[1.,2.,0.],[0.,.2,1.]])
        B = x.new_tensor([[3.,0.],[1.,1.]])
        z,w = x@E,torch.linspace(0.,1.,len(x),dtype=x.dtype)
        base = SimpleNamespace(autoencoder=SimpleNamespace(encode=lambda u,t:u/t,decode=lambda u:u))
        expert = SimpleNamespace(encoder=lambda u:u@E,decoder=lambda u:u@D)
        local = SimpleNamespace(origin=z.mean(0),precondition=B,design=lambda u:u)
        result = penalty(base,expert,local,x,z,w,2.)

        # All observations except the center belong to its neighborhood.
        def centered(u):
            block = torch.stack([torch.cat((u[:i],u[i+1:])) for i in range(len(u))])
            return block-block.mean(1,keepdim=True)
        dx,dz = centered(x),centered(z)
        energy = dx.square().sum(-1).mean(1)
        eye = torch.eye(3,dtype=x.dtype)
        eps = (3**.5/99.)*torch.cat((eye,-eye))
        along,normal = eps@P,eps@(eye-P)
        f = (normal@E@B).square().sum()/(eps@E@B).square().sum()
        variants = dict(normal_cov=(normal,0.),along_cov=(along,0.),
                        preserve_cov=(eps,along),matched_cov=(f.sqrt()*eps,0.))
        self.assertEqual(set(variants),set(result))
        for tag,(noise,target) in variants.items():
            with self.subTest(tag=tag):
                G,H,info = result[tag]
                W = (.2*D.flip(1)).requires_grad_()
                codes = dz[:,:,None,:]+noise@E
                desired = (dx[:,:,None,:]+target).expand(-1,-1,len(eps),-1)
                residual = desired-codes@(D+W)
                mse = residual.square().sum(-1).mean((1,2))
                loss = .5*(.025*2.)**2*(w*mse/energy).sum()
                grad, = torch.autograd.grad(loss,W)
                torch.testing.assert_close(G@W-H,grad,atol=1.e-12,rtol=1.e-10)
                a,b = codes.flatten(1,2),desired.flatten(1,2)
                error = (b-a@(torch.linalg.pinv(a)@b)).square().sum((1,2))
                self.assertAlmostEqual(info['explained'],float((1-error/b.square().sum((1,2))).mean()))
                self.assertAlmostEqual(info['normal_fraction'],float(f))
