"""Check frozen time-series routing against independent per-expert predictions."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import echo_series as series
    from timeseries.series import Series


class TestEchoSeries(unittest.TestCase):
    @torch.no_grad()
    def test_windows_current_first_and_prior_metrics(self):
        with TemporaryDirectory() as folder:
            for name,c,m in [('weather',3,1),('traffic',1,24),('sdwpf',2,24)]:
                raw = np.random.default_rng(5).normal(size=(200,2,c)).astype('f')
                raw[166,1,0] = np.nan
                np.savez(Path(folder)/(name+'.npz'),x=raw)
                ds = Series(name,'cpu',folder)
                train = raw[:140].astype(float)
                data = (raw-train.mean(0))/train.std(0)
                windows = [data[i-m+1:i+1,k][::-1].flatten()
                           for k in range(2) for i in range(160+m-1,200)
                           if k==0 or not i-m<166<=i]
                x = ds.from_ranks(ds.test,np.arange(len(ds.test)))
                np.testing.assert_allclose(x.numpy(),windows,atol=1.e-6)
                torch.manual_seed(7)
                net = series.MoE_BottleneckNet(ds.width,n_experts=2)
                if name=='sdwpf':
                    net.autoencoder = series.TemporalNet(c)
                net.eval()
                w,s,_ = series.fit(net,ds.get(ds.train))
                scores = list(series.measure(ds,net,w.float(),s))
                self.assertEqual(len(scores),6)
                for r in scores:
                    pred,_ = series.Router(net,w.float(),s,r['arm'])(.99*x,
                        x.new_full((len(x),1),.99),hard=r['mode']=='hard')
                    err = (pred-x).double()
                    self.assertEqual(r['n'],len(windows))
                    self.assertAlmostEqual(r['full'],float(err.square().mean().sqrt()),places=6)
                    self.assertAlmostEqual(r['end'],float(err[:,:c].square().mean().sqrt()),places=6)
                    if m==1:
                        self.assertEqual(r['full'],r['end'])

    @torch.no_grad()
    def test_router_and_verifier_on_both_backbones(self):
        torch.manual_seed(33)
        for base,width in [(series.BottleneckNet(7),7),(series.TemporalNet(2),48)]:
            net = series.MoE_BottleneckNet(width,n_experts=3)
            net.autoencoder = base
            net.double().eval()
            x = torch.randn(13,width,dtype=torch.double)
            w = .03*torch.randn(64,width,dtype=x.dtype)
            scale = x.new_tensor(9.)
            self.assertLess(series.verify(net,x,w,scale,.41),1.e-8)
            for time in (.7,.99):
                t = x.new_full((len(x),1),time)
                h = base.encode(t*x,t)
                y = torch.stack([base.decode(m(h)[0]) for m in net.moe.experts],1)
                dh = torch.stack([base.encode(.99*p,t.new_full(t.shape,.99))-h for p in y.unbind(1)],1)
                prior = net.moe.gate(h)
                variance = ((1-time)/time)**2-(1/99)**2 if time<.99 else 0.
                for arm,e in [('prior',None),('cycle',dh.norm(dim=2)/scale),('metric',(dh@w).norm(dim=2))]:
                    router = series.Router(net,w,scale,arm)
                    self.assertIs(router.autoencoder,base)
                    cost = 0. if e is None else ((e-.025).clamp_min(0)/.0125).square()
                    s = prior-cost/(1+cost*variance/.025**2)
                    for hard in (False,True):
                        p = torch.nn.functional.one_hot(s.argmax(1),3).to(x) if hard else s.softmax(1)
                        pred,g = router(t*x,t,hard=hard)
                        torch.testing.assert_close(g,p[:,:,None])
                        torch.testing.assert_close(pred,(p[:,:,None]*y).sum(1))
            with patch.object(series.Router,'forward',return_value=(x,x.new_zeros((len(x),3,1)))):
                with self.assertRaises(AssertionError):
                    series.verify(net,x,w,scale,.41)

    def test_unequal_batches_and_winner_edits(self):
        # The third observation has equal errors under different expert labels.
        x = torch.zeros(3,4)
        y = torch.tensor([[[1.]*4,[3.]*4],[[4.]*4,[2.]*4],[[5.]*4,[-5.]*4]])
        logits = torch.tensor([[[1.,0.]]*3,[[0.,1.]]*3,[[1.,0.],[0.,1.],[1.,0.]]])
        ds = SimpleNamespace(test=range(3),width=4,C=2,device='cpu',
                             stream=lambda part,size:[(0,x[:2]),(1,x[2:])])
        with patch.object(series,'policies',side_effect=[(y[:2],logits[:,:2]),(y[2:],logits[:,2:])]):
            result = list(series.measure(ds,None,None,None))
        for row in result:
            expected = {'prior':(0,0,0),'cycle':(3,1,1),'metric':(1,1,0)}
            self.assertEqual(tuple(row[k] for k in ('changed','better','worse')),expected[row['arm']])
            self.assertAlmostEqual(row['oracle_hard'],10**.5)
        ds.test = range(4)
        with patch.object(series,'policies',side_effect=[(y[:2],logits[:,:2]),(y[2:],logits[:,2:])]):
            with self.assertRaisesRegex(ValueError,'incomplete'):
                list(series.measure(ds,None,None,None))
