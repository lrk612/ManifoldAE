"""Noisy-state coordinate refinement on a line embedded in two dimensions."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from observed_step import update,variants
    from direction_mesh import frame_errors,inverse_bound
    from patch_model import Model
    from core.model import MoE_AE
    from core.phase2 import sample,sampling_prediction
    from pde.conv_backbone import SpatialMoEBottleneckNet


class Line(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = nn.Sequential(nn.ReLU())

    def encode(self,x,t):
        return 2*x/t

    def decode(self,h):
        return self.decoder(h)

    def forward(self,x,t):
        return x*t


class ObservedStepTests(unittest.TestCase):
    @torch.no_grad()
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            moe = MoE_AE(2,1,2)
            moe.gate = nn.Linear(2,2)
            moe.gate.weight.copy_(torch.diag(torch.tensor([.125,.25])))
            moe.gate.bias.copy_(torch.tensor([-.5,0.]))
            for sign,e in zip((1.,-1.),moe.experts):
                e.encoder = nn.Linear(2,1,bias=False)
                e.encoder.weight.copy_(torch.tensor([[.5,sign]]))
                e.decoder = nn.Sequential(nn.Linear(1,2,bias=False))
                e.decoder[0].weight.copy_(torch.tensor([[1.],[0.]]))
        self.base = Model(Line(),moe).double().eval().requires_grad_(False)
        u = torch.linspace(1.,3.,9,dtype=torch.double)
        train = torch.stack((u,0*u),1)
        self.radius = u.std(unbiased=False)
        self.var = (u[:,None]-u).square().amax(1).median()
        self.models,_ = variants(self.base,train)
        self.net = self.models['raw_step']

    def explicit(self,x,t,hard):
        u,v = (x/t).split(1,1)
        z = torch.cat((u+2*v,u-2*v),1)
        # ReLU gives slope 1 on the positive half-line and 0 otherwise.
        dz = torch.where(z>0,(u-z)/(1.01+1.e-12),0.)
        t = t.to(x)
        gain = ((self.var+1./99**2)/(self.var+((1-t)/t)**2)).clamp_max(1.)
        z = z+gain*dz/torch.sqrt(1+(dz/(.05*self.radius))**2)
        p = self.base.moe.gate(self.base.autoencoder.encode(x,t)).softmax(1)
        if hard:
            p = nn.functional.one_hot(p.argmax(1),2).to(x)
        y = (p*z.relu()).sum(1,keepdim=True)
        return torch.cat((y,0*y),1),p,z

    def test_noisy_forward_and_decoder_inputs(self):
        t = torch.tensor([[.45],[.85],[.99]],dtype=torch.double)
        eps = t.new_tensor([[0.,1.],[-1.,-1.],[.3,.7]])
        x = t*t.new_tensor([[1.,0.],[3.,0.],[2.,0.]])+(1-t)*eps
        for model in (self.net,self.models['raw_safe']):
            h = model.autoencoder.encode(x,t)
            original = self.base.autoencoder.encode(x,t)
            torch.testing.assert_close(h,torch.cat((original,x/t,t),1))
            torch.testing.assert_close(model.moe.gate(h),self.base.moe.gate(original))
            for expert in model.moe.experts:
                def check_dim(layer,args):
                    self.assertEqual(args[0].shape,(len(x),1))
                self.addCleanup(expert.decoder[0].register_forward_pre_hook(check_dim).remove)
            for hard in (False,True):
                y,p,z = self.explicit(x,t,hard)
                torch.testing.assert_close(model(x,t,hard),(y,p[:,:,None]))
                actual = torch.cat([e.encoder(h) for e in model.moe.experts],1)
                torch.testing.assert_close(actual,z)
                if not hard:
                    # A hidden-space mixture would use the wrong side of ReLU.
                    self.assertLess(float((p*z).sum(1).relu()[0]),float(y[0,0]))

    def test_sample_across_switch(self):
        noise = torch.tensor([[.4,-.8],[-.8,.9],[1.,.02]],dtype=torch.double)
        times = torch.linspace(.01,.99,5)
        for hard in (False,True):
            x = noise.clone()
            expected = []
            for time in times:
                t = time.expand(len(x),1)
                if time<.4:
                    y,p = self.base.autoencoder(x,t),None
                else:
                    y,p,_ = self.explicit(x,t,hard)
                    expected.append(p)
                torch.testing.assert_close(sampling_prediction(self.net,x,t,.4,hard),(y,p))
                x = x+(y-x)/(1-t)*(times[1]-times[0])
            result,_,gates = sample(self.net,None,steps=len(times),t_speciation=.4,
                                    initial_noise=noise,hard=hard)
            torch.testing.assert_close(result,x)
            torch.testing.assert_close([torch.from_numpy(g) for g in gates],expected)

    def test_state_only_affects_update(self):
        # Hold h fixed to isolate the current observation's contribution.
        packed = torch.tensor([[4.,0.,2.,0.,.99],[4.,0.,2.3,0.,.99]],dtype=torch.double)
        gate = self.net.moe.gate(packed)
        torch.testing.assert_close(gate[0],gate[1])
        enc = self.net.moe.experts[0].encoder
        z,dz = enc.proposal(packed)
        torch.testing.assert_close(z,packed.new_full((2,1),2.))
        self.assertEqual(float(dz[0,0]),0.)
        self.assertTrue(0.<float(dz[1,0])<.05*self.radius)
        torch.testing.assert_close(enc(packed)[1],enc(packed[1:])[0])

    def test_spatial_proposal_includes_bottleneck_projection(self):
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(65)
            net = SpatialMoEBottleneckNet((1,16,17),bottleneck_dim=4).double()
            x = torch.randn(3,16*17,dtype=torch.double)
        full = update(net,x,x.new_tensor(.1))
        t = x.new_full((len(x),1),.8)
        h = full.autoencoder.encode(x,t)
        e = full.moe.experts[0]
        z,dz = e.encoder.proposal(h)
        def decode(code):
            return full.autoencoder.decode(e.decoder(code))
        y,b = torch.func.jvp(decode,(z,),(torch.ones_like(z),))
        norm2 = b.square().sum(1,keepdim=True)
        self.assertTrue((norm2>0).all())
        u = (b*(x/t-y)).sum(1,keepdim=True)/(1.01*norm2+1.e-12)
        expected = u/torch.sqrt(1.+norm2*u.square()/(.05*e.encoder.radius)**2)
        torch.testing.assert_close(dz,expected,atol=1.e-9,rtol=1.e-8)

    def test_tangent_identity_and_remaining_normal_derivative(self):
        x = torch.tensor([2.,0.],dtype=torch.double)
        t = x.new_tensor([[.99]])
        def deriv(net):
            def predict(u):
                h = net.autoencoder.encode(.99*u[None],t)
                return net.moe.experts[0].encoder(h).squeeze()
            return torch.func.jacrev(predict)(x)
        torch.testing.assert_close(deriv(self.base),x.new_tensor([1.,2.]))
        # At zero residual the smooth bound has unit slope, leaving only ridge bias.
        remaining = 2*(1-1/(1.01+1.e-12))
        torch.testing.assert_close(deriv(self.net),x.new_tensor([1.,remaining]))
        self.assertLess(remaining,.02)

    def test_frame_errors_match_full_jacobian(self):
        rng = torch.Generator().manual_seed(35)
        B,A,Jt = torch.randn(3,6,7,2,dtype=torch.double,generator=rng)
        Q = torch.linalg.qr(A).Q
        P,F = Q@Q.mT,B@Jt.mT
        def energy(v):
            return v.square().sum((1,2))
        target = energy(F@P-P),energy(F-F@P)
        torch.testing.assert_close(frame_errors(B,Jt.mT,Q),target)

    def test_normal_bound_is_sharp_and_requires_full_tangent_rank(self):
        Q = torch.eye(4,dtype=torch.double)[:,:2][None]
        J = Q.new_tensor([[[2.,1.,3.,0.],[0.,1.,0.,1.]]])
        B = Q@torch.linalg.inv(J@Q)
        P = Q@Q.mT
        response = torch.linalg.matrix_norm(B@J@(torch.eye(4)-P))
        for a in (1.,.75,0.):
            exact,lower = inverse_bound(a*B,J,Q)
            torch.testing.assert_close(exact,response)
            torch.testing.assert_close(lower,a*response)
        # Invertible reparameterization of the local coordinates.
        R = Q.new_tensor([[2.,-1.],[3.,4.]])
        exact,_ = inverse_bound(B@torch.linalg.inv(R),R@J,Q)
        torch.testing.assert_close(exact,response)
        with self.assertRaises(ValueError):
            inverse_bound(B,J-J@P,Q)
