"""Check the active constraints and the finite-difference overlap loss."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1] / 'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from guard import Domains, bridge, local_decode, differential


def charts():
    # Both charts give the identity in observation space, in different coordinates.
    def affine(slope,offset):
        seq = nn.Sequential(nn.Linear(1,1),nn.Identity(),nn.Linear(1,1)).double()
        with torch.no_grad():
            seq[0].weight.fill_(slope)
            seq[0].bias.fill_(offset)
            seq[2].weight.fill_(1.)
            seq[2].bias.zero_()
        return seq
    with torch.random.fork_rng(devices=[]):
        pair = [SimpleNamespace(encoder=affine(1,0),decoder=affine(1,0)),
                SimpleNamespace(encoder=affine(-2,4),decoder=affine(-.5,2))]
    base = SimpleNamespace(encode=lambda x,t:x/t,decode=nn.Identity())
    return SimpleNamespace(autoencoder=base,moe=SimpleNamespace(experts=pair,n_experts=2))


class GuardTests(unittest.TestCase):
    def test_oblique_projection_is_invertible_but_not_symmetric(self):
        net = charts()
        # Encoder B=[1,1] and decoder T=[1,0]^T give BT=1 but an oblique TB.
        net.autoencoder.encode = lambda x,t:x.sum(1,keepdim=True)/t
        net.autoencoder.decode = lambda z:torch.cat([z,0*z],1)
        x = torch.tensor([[1.,0.],[.5,.5]],dtype=torch.double)
        ids = torch.tensor([0,1])
        span = torch.eye(2,dtype=x.dtype)
        inv,sym = differential(net,x,ids,span)
        self.assertAlmostEqual(float(inv),0.)
        self.assertAlmostEqual(float(sym),1.)
        self.assertGreater(float(torch.autograd.grad(sym,net.moe.experts[0].decoder[0].weight)[0]),0.)
        _,restricted = differential(net,x,ids,span[:,:1])
        self.assertAlmostEqual(float(restricted),0.)

    def test_separate_point_and_secant_banks(self):
        x = torch.tensor([[-5.],[-2.],[-.01],[.001],[.002],[1.]])
        h = torch.cat([x,torch.tensor([[4.],[0.],[0.],[0.],[.08],[0.]])],1)
        gate = lambda h: torch.stack([-h[:,0],h[:,0]],1)*1000
        expert = lambda h: (h[:,:1]+h[:,1:],None)
        net = SimpleNamespace(autoencoder=SimpleNamespace(decode=nn.Identity()),
                              moe=SimpleNamespace(gate=gate,experts=[expert,expert]))
        region = Domains(net,x,h,width=2)
        i,k,a,b,l = region.worst(net,x,h,1)[0].tolist()
        self.assertEqual((i,k),(0,0))
        self.assertEqual((sorted([a,b]),l),([3,4],1))
        # Changing the residuals must update the bank without changing the domains.
        h[4,1] = 0.
        _,_,a,b,l = region.worst(net,x,h,1)[0].tolist()
        self.assertEqual((sorted([a,b]),l),([0,1],0))

    def test_open_candidates_and_seam_directions(self):
        x = torch.tensor([[-2.],[-.5],[0.],[.25],[.5],[2.]])
        gate = lambda h: torch.cat((torch.zeros_like(h),h),1)
        net = SimpleNamespace(moe=SimpleNamespace(gate=gate))
        region = Domains(net,x,x,width=1)
        self.assertEqual([ids.tolist() for _,ids,_ in region.blocks],[[0,1,2,3],[2,3,4,5]])
        self.assertEqual(set(map(tuple,region.seam.tolist())),{(2,0,1),(3,1,0)})

    def test_selected_decoder_and_gradients(self):
        moe = charts().moe
        z = torch.tensor([[1.],[3.],[-1.]],dtype=torch.double,requires_grad=True)
        k = torch.tensor([1,0,1])
        pred = local_decode(moe,z,k)
        ref = torch.stack([moe.experts[j].decoder(v) for v,j in zip(z,k.tolist())])
        torch.testing.assert_close(pred,ref)
        params = [z]+[p for branch in moe.experts for p in branch.decoder.parameters()]
        def gradients(y):
            return torch.autograd.grad(y.square().sum(),params)
        for a,b in zip(gradients(pred),gradients(ref)):
            torch.testing.assert_close(a,b)

    def test_matching_affine_charts_and_endpoint_shift(self):
        net = charts()
        x = torch.tensor([[-2.],[2.]],dtype=torch.double)
        seam = torch.tensor([[0,0,1],[1,1,0]])
        def loss():
            return bridge(net,x,x,seam,torch.full_like(x,.125),x.square().mean()).item()
        self.assertAlmostEqual(loss(),0.)
        with torch.no_grad():
            net.moe.experts[1].decoder[2].bias.add_(1.)
        self.assertAlmostEqual(loss(),1./8)

    def test_equal_endpoints_with_mismatched_derivative(self):
        net = charts()
        target = net.moe.experts[1].decoder[2].weight
        with torch.no_grad():
            target.fill_(2.)
        # At x=0 both charts reconstruct exactly. Only the slope error contributes.
        x = torch.zeros((1,1),dtype=torch.double)
        loss = bridge(net,x,x,torch.tensor([[0,0,1]]),torch.full_like(x,.125),x.new_tensor(1.))
        self.assertAlmostEqual(loss.item(),.05**2)
        self.assertAlmostEqual(torch.autograd.grad(loss,target)[0].item(),2*.05**2)
