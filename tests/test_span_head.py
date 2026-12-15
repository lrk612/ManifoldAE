"""Ridge trust proxy versus actual coordinate RMS on independent CPU fixtures."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import span_head as span
    from echo_rank import train_head
    from chord_draw import timed_weights
    from pilot import smooth,MoE_BottleneckNet


class TestSpanHead(unittest.TestCase):
    def fit(self,spread,rms):
        layer = torch.nn.Linear(2,1).double().requires_grad_(False)
        layer.weight.copy_(torch.tensor([[1.,0.]]))
        x = torch.tensor([[3+a,7+b*spread] for a in (-1,1) for b in (-1,1)],dtype=torch.double)
        jac = x.new_tensor([[[1.,0.]], [[-.09,.02]]])
        before = layer(x)
        record = train_head(x,jac,layer,x.new_ones(2),1.,rms=rms)
        after = layer(x)
        drift = (after-before).norm()/(before-before.mean(0)).norm()
        self.assertAlmostEqual(record['drift'],float(drift))
        self.assertAlmostEqual(record['after'],float((jac@layer.weight.T).min()))
        torch.testing.assert_close(after.mean(0),before.mean(0))
        return record

    def test_only_ridge_would_clip(self):
        old,new = self.fit(1.e-5,False),self.fit(1.e-5,True)
        self.assertNotIn('raw_min',old)
        self.assertEqual(old['calls'],new['calls'])
        self.assertLess(old['after'],0.)
        self.assertAlmostEqual(old['factor']*new['proxy_norm'],.01)
        self.assertLess(new['raw_drift'],.01)
        self.assertEqual(new['factor'],1.)
        self.assertGreater(new['after'],.045)
        self.assertEqual(new['remaining'],0)

    def test_true_clip_rechecks_full_probe_set(self):
        r = self.fit(.005,True)
        self.assertLess(r['factor'],1.)
        self.assertAlmostEqual(r['drift'],.01)
        self.assertAlmostEqual(r['raw_drift']*r['factor'],.01)
        self.assertEqual((r['raw_remaining'],r['remaining']),(0,1))

    def test_same_head_checkpoint_and_replay(self):
        torch.manual_seed(45)
        net = smooth(MoE_BottleneckNet(64,intrinsic_dim=2,n_experts=2),6).double().eval()
        x = torch.zeros(56,64,dtype=torch.double)
        x[:,:2] = torch.randn(56,2,dtype=torch.double)
        state = {}
        with patch.object(span,'save_state',side_effect=lambda p,s:state.update(s)),\
             patch.object(torch,'load',return_value=state):
            restored,records,changed = span.learn(net,x,Path('mock'))
        self.assertEqual(state['changed'],changed)
        self.assertEqual(span.check(net,restored),changed)
        self.assertTrue(any('replayed_drift' in r for r in records))

    def test_two_policies_clip_and_decode_all_batches(self):
        class Expert:
            def __init__(self,offset):
                self.offset = offset

            def encoder(self,h):
                return h

            def __call__(self,h):
                return h+h.new_tensor([self.offset,0.]),h

        def gate(h):
            return torch.stack([-h[:,0],h[:,0]],1)
        base = SimpleNamespace(encode=lambda x,t:x/.99,decode=lambda f:f)
        moe = SimpleNamespace(gate=gate,experts=[Expert(0.),Expert(.04)])
        net = SimpleNamespace(autoencoder=base,moe=moe)
        x = torch.cartesian_prod(torch.linspace(-2.,2.,263),torch.arange(2.)).double()
        a = np.arange(0,len(x)-2,2)
        faces = np.vstack((np.c_[a,a+2,a+3],np.c_[a,a+3,a+1]))
        rows = span.measure(net,x,torch.eye(2,dtype=x.dtype),1.,1.,faces)
        self.assertEqual(len(rows),8)
        for row in rows:
            s = gate(x)
            if row['arm']=='metric':
                s[:,1] -= ((.04-.025)/.0125)**2
            g = timed_weights(s,x.new_full((len(x),1),.99))[:,1]
            self.assertAlmostEqual(row['hard'],.04*float((s.argmax(1).double().mean()).sqrt()))
            self.assertAlmostEqual(row['soft'],.04*float(g.square().mean().sqrt()))
            self.assertEqual(row['reason'],'pass')
            self.assertEqual(row['covered'],len(x))
            self.assertEqual(row['double_ok'],row['overlap'])
            self.assertEqual(row['overlap'],int(((s[:,1]-s[:,0]).abs()<.5).sum()))
