"""Sensor offsets stay fixed along each path, with clean targets and actual gates."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

TESTS = Path(__file__).resolve().parent
ATLAS = TESTS.parent/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),str(TESTS),*sys.path]):
    import weave_bias as bias
    import weave_flow as flow
    import slope_match
    import test_weave_flow as sample


class TestWeaveBias(unittest.TestCase):
    def test_pathwise_offsets(self):
        p = torch.eye(6,dtype=torch.double)[:3]
        data = list(bias.offsets(p,10))
        self.assertEqual(len(data),7)
        self.assertEqual(len({bias.digest(x) for _,_,x in data}),7)
        for seed,noise,x in data:
            self.assertEqual(x.shape,(10,6))
            expected = x.new_full((10,),.01 if seed else 0.)
            torch.testing.assert_close(x.norm(dim=1),expected)
            if noise=='outside':
                self.assertEqual(float(x[:,:3].abs().max()),0)
            if noise=='inside':
                self.assertEqual(float(x[:,3:].abs().max()),0)

    def verify(self,device,identity=False):
        f = sample.TestWeaveFlow()
        f.setUp()
        f.tracks.projection = torch.eye(4,dtype=torch.double)[:3]
        f.tracks.original = f.tracks.grid(1).float().double()@f.tracks.projection
        f.ds.high = f.tracks.original.flatten(0,1)
        w = torch.eye(4,dtype=torch.double)
        if identity:
            for m in f.net.moe.experts:
                m.factor.fill_(1.)
        args = (w,w.new_tensor(1.),1.,f.params,device)
        with patch.object(bias,'cached',return_value=f.data), \
                patch.object(flow,'cached',return_value=f.data),redirect_stdout(StringIO()):
            old,_ = flow.evaluate(f.net,f.ds,*args)
            summary,cases = bias.evaluate(f.ds,f.net,*args)
        self.assertEqual(len(summary),14)
        self.assertEqual(len(cases),12)
        refs = {r['policy']:r for r in old if r['grid']==16}
        for r in summary:
            p = r['policy']
            self.assertEqual(r['matched']+r['lost'],refs[p]['valid'])
            self.assertEqual(r['matched']+r['added'],r['valid'])
            self.assertEqual(r['gate_checked'],34)
            self.assertEqual(r['root_checked'],39*(r['switches']+r['compound_1x']))
            self.assertEqual(r['scope'],'one_per_path')
            if identity:
                self.assertAlmostEqual(r['hard'],r['amplitude'])
                self.assertAlmostEqual(r['tie_side_max'],r['amplitude'])
            if r['noise']=='none':
                self.assertEqual(r['maximum'],0.)
                for k in ('root_hash','valid','tie_side_max','bad','overlap','switches'):
                    self.assertEqual(r[k],refs[p][k])
        if not identity:
            self.assertNotEqual(refs['metric']['root_hash'],refs['wide']['root_hash'])
        for r in cases:
            self.assertEqual(r['path'],r['shifted_path'])
            self.assertEqual(r['src'],r['shifted_src'])
            self.assertEqual(r['dst'],r['shifted_dst'])
            self.assertAlmostEqual(r['absolute'],abs(r['frame']-r['shifted']))

    def test_cpu(self):
        self.verify('cpu')

    @torch.no_grad()
    def test_identity_against_unshifted_truth(self):
        self.verify('cpu',True)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_gpu(self):
        self.verify('cuda')
