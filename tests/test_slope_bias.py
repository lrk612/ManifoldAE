"""Offsets act only on observed input. Assess all residuals against the physical state."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import slope_bias as bias
    import slope_match
    from test_slope_dense import Short,Base,Gate,Expert


class TestBias(unittest.TestCase):
    def test_noise_subspaces(self):
        p = torch.randn(3,64,dtype=torch.double,generator=torch.Generator().manual_seed(53))
        q = torch.linalg.qr(p.T,mode='reduced').Q
        d = dict(bias.shifts(p,10))
        for name,x in d.items():
            ref = x.new_full((len(x),),0. if name=='none' else .01)
            torch.testing.assert_close(x.norm(dim=1),ref)
        self.assertLess(float((d['outside']@q).norm()),1.e-13)
        self.assertLess(float((d['inside']-(d['inside']@q)@q.T).norm()),1.e-13)

    def test_clean_root_and_perturbed_truth(self):
        tracks = Short()
        net = nn.Module()
        net.autoencoder = Base()
        net.moe = nn.Module()
        net.moe.gate = Gate()
        net.moe.experts = nn.ModuleList([Expert(1.) for _ in range(3)])
        w = torch.eye(3,dtype=torch.double)
        gate = bias.Echo(net,w,w.new_tensor(1.),'metric')
        dense = bias.Dense(tracks,'cpu')
        points = tracks.grid(16)
        clean = None
        for size in (0.,.01):
            offset = w[0].expand(2,-1)*size
            scores,errors = bias.predict(net,points.flatten(0,1),offset[0],w,1.)
            torch.testing.assert_close(errors,torch.full_like(errors,size))
            win = scores.argmax(1).view(2,-1)
            roots = bias.switches(net,gate,dense,win,offset,1.)
            if clean is None:
                clean = roots
            metrics,case = bias.compare(clean,roots)
            self.assertTrue(metrics['matched']>0)
            self.assertEqual(metrics['maximum']>0,size>0)
            self.assertEqual(case['path'],case['shifted_path'])
            self.assertEqual(case['src'],case['shifted_src'])
            self.assertEqual(case['dst'],case['shifted_dst'])
            for r in roots:
                self.assertAlmostEqual(r['error'],size)
