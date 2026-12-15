"""Decoding across a gate equality and velocity-weighted replay."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from hinge_fit import cost,deficit
    from hinge_replay import audit,draw_key,make_pool,weights
    from hinge_report import check_states
    from hinge_trace import compare
    from core.model import MoE_BottleneckNet
    from core.phase2 import sampling_prediction


class Guard(unittest.TestCase):
    def test_hinge_and_distinct_reserve(self):
        d = torch.tensor([.05,.22,.61],requires_grad=True)
        old = torch.tensor([.02,.18,.44])
        v = cost(d,old,'shared')
        self.assertAlmostEqual(float(v.detach()),.12)
        torch.testing.assert_close(cost(d,old,'buffer'),4*v)
        self.assertGreater(float(cost(d,old,'reserve').detach()),.12)
        v.backward()
        torch.testing.assert_close(d.grad,torch.tensor([0.,0.,1./3]))
        with self.assertRaises(ValueError):
            cost(d,old,'distill')

    def test_higher_scoring_third_chart(self):
        net = MoE_BottleneckNet(4,n_experts=3)
        logits = torch.tensor([[.1,.1,.7],[.4,.7,.2]],requires_grad=True)
        with patch.object(net.moe.gate,'forward',return_value=logits):
            v = deficit(net,torch.zeros(2,4),torch.tensor([[0,1],[0,1]]))
        torch.testing.assert_close(v,torch.tensor([.6,.3]))
        v.sum().backward()
        self.assertEqual(float(logits.grad[0,2]),1.)

    def test_repair_and_new_failure_cancel(self):
        before = torch.tensor([[0,1],[2,3]])
        after = torch.tensor([[2,1],[0,3]])
        a,b = compare(dict(band=before,next=after))
        self.assertEqual(a['failed'],b['failed'])
        self.assertEqual((b['recovered'],b['added']),(1,1))
        check_states(b,a,b)
        for field in ['ok_to_ok','added','recovered']:
            with self.assertRaises(ValueError):
                check_states(dict(b,**{field:b[field]+1}),a,b)


class Replay(unittest.TestCase):
    def test_normalized_step_weights(self):
        t = torch.tensor([.1,.5,.75],dtype=torch.double)
        torch.testing.assert_close(weights(t,False),torch.ones_like(t))
        w = weights(t,True)
        self.assertAlmostEqual(float(w.mean()),1.)
        self.assertAlmostEqual(float(w[2]/w[1]),4.)

    def test_cdf_excludes_zero_weight(self):
        p = torch.tensor([[0.,.5,.5],[.4,.5,.1],[.0,1.,.0]])
        k = draw_key(p,torch.tensor([[0.],[.4],[.7]]))
        torch.testing.assert_close(k,torch.tensor([1,1,1]))

    @torch.no_grad()
    def test_replay_inputs_match_pre_update_euler_states(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(4)
            net = MoE_BottleneckNet(8,n_experts=3).eval()
            x = torch.randn(31,8)
            for field in (False,True):
                pool = make_pool(net,x,.975,304,field,8)
                h,k,_,grid = pool['roll']
                self.assertEqual(len(h),32)
                self.assertTrue(torch.equal(grid,pool['forward'][3]))
                times = torch.linspace(.01,.99,100)
                dt = times[1]-times[0]
                idx = 0
                for hard in (False,True):
                    state = torch.randn(8,8,generator=torch.Generator().manual_seed(304))
                    for time in times:
                        t = time.expand(8,1)
                        y,g = sampling_prediction(net,state,t,.975,hard)
                        if g is not None:
                            torch.testing.assert_close(h[idx:idx+8],net.autoencoder.encode(state,t))
                            if hard:
                                torch.testing.assert_close(k[idx:idx+8],g.argmax(1))
                            idx += 8
                        if field:
                            state = state+(y-state)*(dt/(1-time))
                        else:
                            state = state+(y-state)/(1-t)*dt
                self.assertEqual(idx,len(h))
                self.assertTrue(all(r['mse']<1.e-10 for r in audit(net,pool,1.)))
                self.assertFalse(torch.equal(h,pool['forward'][0]))


if __name__=='__main__':
    unittest.main()
