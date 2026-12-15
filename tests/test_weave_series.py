"""Compare the frozen time-series controls against ECHO on identical windows."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import weave_series as series
    import echo_series as echo


class TestWeaveSeries(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(138)

    @torch.no_grad()
    def test_metric_all_streams_and_readout(self):
        for width,c in [(7,7),(24,1),(48,2)]:
            net = echo.MoE_BottleneckNet(width,n_experts=3)
            if c==2:
                net.autoencoder = echo.TemporalNet(c)
            net.eval()
            x = torch.randn(79,width)
            ds = SimpleNamespace(test=range(len(x)),width=width,C=c,device='cpu',
                                 stream=lambda part,size:[(0,x[:32]),(1,x[32:])])
            w,scale,r = series.fit(net,x)
            w = w.to(x)
            params,details = series.calibrate(net,x,w,r)
            self.assertGreaterEqual(details['wide']['train_overlap'],details['metric']['train_overlap'])
            params['wide'] = w.new_tensor([1.37,.33,.55])
            actual = list(series.measure(ds,net,w,r,params))
            ref = [v for v in echo.measure(ds,net,w,scale) if v['arm']=='metric']
            self.assertEqual(len(actual),4)
            for v,old in zip(actual,ref):
                self.assertEqual({k:v[k] for k in old},old)
                self.assertEqual(v['metric_changed'],0)
            for v in actual:
                self.assertEqual(v['bad']+v['rescued']-v['damaged'],actual[0]['bad'])
                self.assertLessEqual(v['unavailable'],len(x)-v['covered'])
                self.assertLessEqual(len(x)-v['covered'],v['bad'])
            delta = series.verify(deepcopy(net).double(),x[:14].double(),w.double(),scale.double(),
                                  {p:t.double() for p,t in params.items()},.42)
            self.assertLess(delta,1.e-8)
            ds.test = range(len(x)+1)
            with self.assertRaisesRegex(ValueError,'incomplete'):
                list(series.measure(ds,net,w,r,params))

    def test_switch_accounting(self):
        # Five changed owners: rescue, damage, neither available, both good and a draw.
        loss = torch.tensor([[.10,.01],[.01,.08],[.11,.07],[.02,.01],[.03,.03]])
        s = torch.tensor([[[1.,0.],[.1,0.],[1.,0.],[.1,0.],[.5,0.]],
                          [[0.,.2],[0.,1.],[0.,.2],[0.,.2],[0.,.5]]])
        winners = torch.cat([torch.tensor([[0,1,1,0,0]]),s.argmax(-1)])
        selected = loss.gather(1,winners.T).T
        counts = series.counts(s,winners,selected,loss<=.05)
        metric,wide = [dict(zip(series.COUNTS,v)) for v in counts.tolist()]
        self.assertEqual((metric['bad'],metric['covered'],metric['overlap'],metric['double_ok']),
                         (2,3,2,1))
        self.assertEqual((wide['metric_changed'],wide['metric_better'],wide['metric_worse']),
                         (5,3,1))
        self.assertEqual((wide['changed'],wide['better'],wide['worse']),(3,2,0))
        self.assertEqual((wide['rescued'],wide['damaged'],wide['unavailable']),(1,1,1))
        self.assertEqual((wide['bad'],wide['covered'],wide['overlap'],wide['double_ok'],
                          wide['points']),(2,3,3,1,8))

    @torch.no_grad()
    def test_paired_generation(self):
        x = torch.randn(247,5)
        ds = SimpleNamespace(device='cpu',test=range(len(x)),from_ranks=lambda part,rank:x[rank])
        net = echo.MoE_BottleneckNet(5,n_experts=2).eval()
        w,scale,_ = series.fit(net,x)
        w = w.to(x)
        params = dict(metric=w.new_tensor([1.,0.,1.]),wide=w.new_tensor([1.3,.2,.7]))
        new = list(series.generate(ds,net,w,params,.87))
        old = list(echo.generate(ds,net,w,scale,.87))
        self.assertEqual(len(new),12)
        self.assertEqual([r for r in new if r['arm']=='metric'],[r for r in old if r['arm']=='metric'])
        for draw in echo.DRAWS:
            rows = [r for r in new if r['draw']==draw]
            self.assertEqual(len(rows),4)
            self.assertEqual(len(set((r['noise'],r['target']) for r in rows)),1)
            self.assertTrue(all(r['steps']==100 and r['n']==192 for r in rows))

    def test_readonly_source(self):
        with self.assertRaises(ValueError):
            series.run('attempt','weather',series.OUT)
        with self.assertRaises(ValueError):
            series.run('../other','weather',series.OUT.parent/'archive')
