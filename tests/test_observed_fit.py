"""Conditional inverse fits must not feed back into the coordinate step."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import chart_tracks
    import observed_fit
    import observed_step
    from refit_interval import limit,secants
    from core.model import MoE_AE
    from patch_model import Model
    from verify import encode


class Bend(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = nn.Sequential(nn.Softplus(beta=2000.),nn.Linear(2,3))
        self.decoder[1].weight.copy_(torch.tensor([[1.,0.],[0.,.25],[0.,0.]]))
        self.decoder[1].bias.copy_(torch.tensor([0.,.015,0.]))

    def encode(self,x,t):
        return x/t

    def decode(self,h):
        return self.decoder(h)


class ObservedFitTests(unittest.TestCase):
    @classmethod
    @torch.no_grad()
    def setUpClass(cls):
        with torch.random.fork_rng(devices=[]):
            moe = MoE_AE(3,1,2)
            moe.gate = nn.Linear(3,2)
            moe.gate.weight.copy_(torch.tensor([[-5.,0.,1.],[5.,0.,-1.]]))
            moe.gate.bias.copy_(torch.tensor([10.,-10.]))
            for k,e in enumerate(moe.experts):
                e.encoder = nn.Linear(3,1)
                e.encoder.weight.copy_(torch.tensor([[1.,0.,0.]]))
                e.encoder.bias.fill_(-.01*k)
                e.decoder = nn.Sequential(nn.Linear(1,2))
                e.decoder[0].weight.copy_(torch.tensor([[1.],[1.-k]]))
                e.decoder[0].bias.copy_(torch.tensor([0.,-.03 if k else -2.]))
            net = Model(Bend(),moe).double().eval().requires_grad_(False)
        # The close pair across the bend forces the first expert to halve its step.
        u = torch.linspace(1.,3.,65,dtype=torch.double)
        u = torch.cat((u,u.new_tensor([1.9999,2.0001]))).sort().values
        cls.train = torch.stack((u,0*u,0*u),1)
        cls.safe = observed_step.variants(net,cls.train)[0]['raw_safe']
        data = chart_tracks.archive(cls.train,[cls.train[None]])
        with patch.object(chart_tracks,'training',return_value=data):
            cls.models,_ = observed_fit.fit(None,net,cls.train)
        cls.t = u.new_tensor([[.82],[.82],[.99]])
        cls.x = cls.t*u.new_tensor([[2.02,0.,.3],[2.02,0.,-.3],[2.0002,.003,0.]])

    def test_fit_uses_and_preserves_selected_coordinates(self):
        self.assertEqual([e.encoder.strength for e in self.safe.moe.experts],[.5,1.])
        self.assertEqual(set(self.models),{'base','obs_cov','code_cov','noise_cov'})
        h = encode(self.safe,self.train)
        scores = self.safe.moe.gate(h)
        for tag,net in self.models.items():
            a = encode(net,self.train)
            torch.testing.assert_close(net.moe.gate(a),scores)
            for k,(old,new) in enumerate(zip(self.safe.moe.experts,net.moe.experts)):
                z = old.encoder(h)
                torch.testing.assert_close(new.encoder(a),z)
                if tag!='base':
                    use = scores.amax(1)-scores[:,k]<.5
                    torch.testing.assert_close(new.decoder.correction.origin,z[use].mean(0))

    def test_residual_uses_only_z_and_soft_mixes_decoded_outputs(self):
        # Changing x3 flips the winner but cannot affect either scalar code.
        h = self.safe.autoencoder.encode(self.x,self.t)
        p = self.safe.moe.gate(h).softmax(1)
        self.assertNotEqual(*p[:2].argmax(1).tolist())
        for tag in observed_fit.TAGS:
            net = self.models[tag]
            outputs,features = [],[]
            for old,new in zip(self.safe.moe.experts,net.moe.experts):
                f,z = old(h)
                torch.testing.assert_close(z[0],z[1])
                delta = new.decoder.correction(z)
                torch.testing.assert_close(delta[0],delta[1])
                self.assertGreater(float(delta[0].norm()),.01)
                expected = self.safe.autoencoder.decode(f)+delta
                features.append(new(h)[0])
                torch.testing.assert_close(net.autoencoder.decode(features[-1]),expected)
                outputs.append(expected)
            def mix(values):
                return (p[:,:,None]*torch.stack(values,1)).sum(1)
            soft,gate = net(self.x,self.t)
            torch.testing.assert_close(gate,p[:,:,None])
            torch.testing.assert_close(soft,mix(outputs))
            self.assertGreater(float((soft-net.autoencoder.decode(mix(features))).abs().max()),.001)

    def test_composed_soft_jvp(self):
        v = self.x.new_tensor([[1.,.1,.2],[-.4,.3,-1.],[.2,.3,1.]])
        def predict(x):
            return self.models['noise_cov'](x,self.t)[0]
        _,dy = torch.func.jvp(predict,(self.x,),(v,))
        _,base = torch.func.jvp(lambda x:self.safe(x,self.t)[0],(self.x,),(v,))
        self.assertGreater(float((dy-base).abs().max()),.001)
        fd = (predict(self.x+1.e-7*v)-predict(self.x-1.e-7*v))/2.e-7
        torch.testing.assert_close(dy,fd,atol=2.e-8,rtol=1.e-7)


class ResidualIntervalTests(unittest.TestCase):
    def test_ball_crossing_including_perpendicular_shift(self):
        a = torch.tensor([[0.,.6],[0.,0.],[-.5,0.]],dtype=torch.double)
        b = a.new_tensor([[2.,.6],[0.,1.],[1.5,0.]])
        torch.testing.assert_close(limit(a,b),a.new_tensor([.4,1.,.75]),atol=1.e-12,rtol=0.)
        with self.assertRaises(ValueError):
            limit(b,a)

    def test_ignore_existing_violations_and_count_each_pair_once(self):
        x = torch.arange(260,dtype=torch.double)[:,None]
        old,new = torch.zeros_like(x),torch.zeros_like(x)
        old[0],new[-1] = 1.1,2.
        result = secants(x,old,new)
        self.assertEqual(result['pairs'],260*259//2)
        self.assertEqual((result['old_bad'],result['new_bad'],result['added']),(1,2,2))
        self.assertAlmostEqual(result['cap'],.5,places=12)
        self.assertEqual(secants(x,new,new)['cap'],1.)
