"""Independent distance and enclosure checks for scalar PDE decoder arcs."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from curve_bound import activation, bounds, distances, enclosure, ranges
    from pde.conv_backbone import SpatialMoEBottleneckNet
    from pilot import smooth


class CurveTests(unittest.TestCase):
    def test_activation_with_independent_error_and_threshold(self):
        c = torch.tensor([-2.,-.2,0.,.12,.25,.9,1.,1.1,4.],dtype=torch.double)
        s = torch.tensor([.1,-.4,.0,.2,-.3,.1,.2,.0,.3],dtype=torch.double)
        r = torch.full_like(c,.08)
        t = torch.linspace(-1,1,301,dtype=c.dtype)[:,None]
        for layer in [nn.ReLU(),nn.Softplus(6),nn.Softplus(2,threshold=2)]:
            a,b,d = activation(layer,c,s,r)
            for e in (-r,r):
                residual = layer(c+s*t+e)-(a+b*t)
                self.assertTrue((residual.abs()<=d+1.e-12).all())

    def test_segment_projection_and_point_arc(self):
        x = torch.tensor([[0.,3.],[5.,0.],[10.,1.]],dtype=torch.double)
        c = torch.tensor([[0.,0.],[10.,0.]],dtype=x.dtype)
        s = torch.tensor([[2.,0.],[0.,0.]],dtype=x.dtype)
        r = torch.tensor([[.3,.4],[0.,0.]],dtype=x.dtype)
        l,u = distances(x,x.square().sum(1,keepdim=True),c,s,r,c)
        torch.testing.assert_close(l,x.new_tensor([2.5,2.5,1.]))
        torch.testing.assert_close(u,x.new_tensor([3.,5.,1.]))

    @torch.no_grad()
    def test_true_spatial_decoder_and_both_experts(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(131)
            net = SpatialMoEBottleneckNet((2,21,18),8,1,2).double().eval()
            x = torch.randn(9,2*21*18,dtype=torch.double)*.1
        base = net.autoencoder
        # Include an odd grid requiring nonzero ConvTranspose output_padding.
        limits = [(-.3,.2,5),(-.2,.4,6)]
        t = torch.linspace(-1,1,81,dtype=x.dtype)[:,None]
        for beta in (0.,6.):
            smooth(net,beta)
            samples,centers = [],[]
            for expert,(a,b,_) in zip(net.moe.experts,limits):
                left,right = a-(b-a)/2,b+(b-a)/2
                mid = x.new_tensor([[(left+right)/2]])
                half = x.new_tensor([[(right-left)/2]])
                c,s,r = enclosure(base,expert,mid,half)
                y = base.decode(expert.decoder(mid+t*half))
                self.assertTrue(((y-c-s*t).abs()<=r+1.e-12).all())
                samples.append(y)
                centers.append(y[5::10])
            lo,hi,_ = bounds(net,x,limits,1.25,8,.5,batch=3)
            unit = 1.25/x.shape[1]**.5
            dense = torch.cdist(x,torch.cat(samples)).amin(1)*unit
            upper = torch.cdist(x,torch.cat(centers)).amin(1)*unit
            torch.testing.assert_close(hi,upper,atol=1.e-11,rtol=0.)
            self.assertTrue(((lo<=dense+1.e-11)&(dense<=hi+1.e-11)).all())

    def test_candidate_ranges_exclude_far_logits(self):
        with torch.random.fork_rng(devices=[]):
            net = SpatialMoEBottleneckNet((2,16,16),2,1,2).double().eval()
        net.autoencoder.encode = lambda x,t:x/t
        net.moe.gate.forward = lambda h:h
        for expert in net.moe.experts:
            expert.encoder.forward = lambda h:h[:,:1]
        x = torch.tensor([[1.,0.],[.25,.5],[-2.,0.]],dtype=torch.double)
        self.assertEqual(ranges(net,x),[(.25,1.,2),(-2.,.25,2)])
        with self.assertRaises(ValueError):
            ranges(net,x[:1])
