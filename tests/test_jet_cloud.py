"""Local tangent planes and independent replay of chart-interior corrections."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import jet_cloud as cloud


def model(d):
    # A biased coordinate on a line (d=1) or the ambient plane (d=2).
    shared = nn.Sequential()
    def encoder(h):
        return .7*h[:,:d]
    encoder.shared = shared
    with torch.random.fork_rng(devices=[]):
        layer = nn.Linear(d,2,bias=False).double()
    weights = [[1.],[2.]] if d==1 else [[1.,0.],[0.,1.]]
    layer.weight = nn.Parameter(torch.tensor(weights,dtype=torch.double),requires_grad=False)
    experts = [SimpleNamespace(encoder=encoder,decoder=nn.Sequential(layer)) for _ in range(2)]
    gate = lambda h:torch.stack([h[:,0],torch.zeros_like(h[:,0])],1)
    ae = SimpleNamespace(encode=lambda q,t:torch.cat([q/t,t],1),decode=shared)
    return SimpleNamespace(moe=SimpleNamespace(gate=gate,experts=experts),autoencoder=ae)


class JetCloudTests(unittest.TestCase):
    def test_frames_match_direct_svd_across_block_boundary(self):
        g = torch.Generator().manual_seed(1301)
        x = torch.randn(391,6,generator=g,dtype=torch.double)
        Q,share = cloud.frames(x,2,count=7)
        for i in (0,383,384,390):
            delta = x-x[i]
            delta = delta[delta.norm(dim=1).argsort()[1:8]]
            _,s,V = torch.linalg.svd(delta,full_matrices=False)
            radius2 = delta.square().sum()/(2*len(delta))
            torch.testing.assert_close(Q[i]@Q[i].T,radius2*torch.eye(2,dtype=x.dtype))
            torch.testing.assert_close(Q[i].T@Q[i]/radius2,V[:2].T@V[:2])
            torch.testing.assert_close(share[i],s[:2].square().sum()/s.square().sum())

    def test_subspace_rotates_translates_and_rescales_without_using_signs(self):
        g = torch.Generator().manual_seed(31)
        x = torch.randn(37,4,generator=g,dtype=torch.double)
        R = torch.linalg.qr(torch.randn(4,4,generator=g,dtype=x.dtype)).Q
        order = torch.randperm(len(x),generator=g)
        Q,share = cloud.frames(x,2)
        translated = x[order]@R+x.new_tensor([2.,-.5,3.,.25])
        for scale in (1.e-14,.125,3.5):
            T,fraction = cloud.frames(scale*translated,2)
            expected = Q[order]@R
            torch.testing.assert_close((T.mT@T)/scale**2,expected.mT@expected)
            torch.testing.assert_close(fraction,share[order])

    def test_tiny_line_keeps_full_energy_and_the_rms_neighbor_radius(self):
        x = torch.arange(5,dtype=torch.double)
        Q,share = cloud.frames(1.e-14*x[:,None],1)
        radius = ((x[:,None]-x).square().sum(1)/4).sqrt()
        torch.testing.assert_close(share,torch.ones_like(x))
        torch.testing.assert_close(Q[:,0,0].abs()/1.e-14,radius)

    def test_degenerate_neighbors_return_zero_only_where_rank_is_missing(self):
        t = torch.tensor([0.,0.,0.,0.,5.,6.,7.],dtype=torch.double)
        x = t[:,None]*t.new_tensor([1.,2.,-1.])
        Q,share = cloud.frames(x,1,count=3)
        self.assertEqual(Q.shape,(7,1,3))
        self.assertEqual(int(Q[:4].count_nonzero()),0)
        torch.testing.assert_close(share,t.new_tensor([0.,0.,0.,0.,1.,1.,1.]))
        for v in cloud.frames(x,2):
            torch.testing.assert_close(v,torch.zeros_like(v))
        for d,count in [(0,3),(2,1),(4,5)]:
            with self.assertRaises(ValueError):
                cloud.frames(x,d,count)

    @torch.no_grad()
    def test_rank_one_neighborhoods_disable_only_plane_term_of_two_dimensional_fit(self):
        # Two well-separated lines give a full-rank global code, locally rank one.
        u = torch.linspace(1.,2.,18,dtype=torch.double)
        x = torch.stack([u.repeat(2),torch.cat([u*0,u*0+8.])],1)
        states = {}
        for tag,state,row in cloud.chart(model(2),0,x,1.):
            self.assertEqual((row['valid'],row['share']),(0,0.))
            states[tag] = state['coef']
        self.assertGreater(float(states['cloud_value'].norm()),0.)
        self.assertEqual(int(states['cloud_plane'].count_nonzero()),0)
        torch.testing.assert_close(states['cloud_joint'],states['cloud_value'])

    def test_one_dimensional_fit_replays_and_freezes_overlap_and_its_derivative(self):
        t = torch.arange(-3.,3.25,.25,dtype=torch.double)
        x = torch.stack([t,2*t],1)
        net,unit = model(1),.6
        layers,log = cloud.fit(net,x,unit)
        self.assertEqual(len(log),6)
        for row in log:
            tag,k = row['tag'],row['expert']
            state = layers[tag][k]
            sign = 1 if k==0 else -1
            take = sign*t>-.5
            n = int(take.sum())
            self.assertEqual((row['d'],row['points'],row['valid']),(1,n,n))
            self.assertAlmostEqual(row['share'],1.)
            self.assertEqual(state['coef'].shape,(n,1))
            expert = net.moe.experts[k]
            shift = cloud.Shift(expert.encoder,**state,gate=net.moe.gate,index=k)
            def delta(q):
                h = cloud.encode(net,q)
                return shift(h)-expert.encoder(h)
            change,slope = torch.func.jvp(delta,(x,),(torch.ones_like(x),))
            protected = sign*t<=.5
            self.assertEqual(int(change[protected].count_nonzero()+slope[protected].count_nonzero()),0)
            self.assertGreater(float(change[~protected].norm()),0.)
            h = cloud.encode(net,x[take])
            original = expert.decoder(expert.encoder(h))
            pred = expert.decoder(shift(h))
            for key,diff in [('rms',original-x[take]),('updated',pred-x[take]),('change',pred-original)]:
                self.assertAlmostEqual(row[key],float(diff.norm())*unit/n**.5,places=11)
            if tag!='cloud_plane':
                self.assertLess(row['updated'],row['rms'])


if __name__=='__main__':
    unittest.main()
