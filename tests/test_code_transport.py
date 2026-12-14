"""Check the chart-wide coefficient solve and the exact acceptance conditions."""
from pathlib import Path
import copy
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import code_transport as move
    import crossing_probe as crossing
    from joined_step import combined
    from observed_step import update
    from pilot import MoE_BottleneckNet,smooth
    from step_eval import same_cover,explicit
    from verify import encode


class TransportTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(334)
        self.sample = lambda *s:torch.randn(*s,dtype=torch.double,generator=rng)

    def test_intersections_use_real_encoder_and_distinct_segments(self):
        edges = crossing.adjacent(torch.tensor([[0,3],[0,3],[2,4],[4,5]]),4)
        self.assertEqual(edges.tolist(),[[0,2],[1,4],[2,4]])
        x = torch.tensor([[-1.,0.,0.],[.1,-1.,1.]],dtype=torch.double)
        y = torch.tensor([[1.,0.,0.],[.1,1.,1.]],dtype=torch.double)
        def code(u):
            a,b,c = u.unbind(1)
            return torch.stack((a+.2*c,b+a.square()),1)
        init = x.new_tensor([[.5,.5]])
        for policy in ('line','hermite'):
            p,t,ok,gap = crossing.refine(code,(x,y,y-x,y-x),init,policy)
            self.assertTrue(bool(ok[0]))
            torch.testing.assert_close(t,x.new_tensor([[.65,.54]]))
            self.assertLess(float(gap[0]),1.e-12)
            self.assertGreater(float((p[1]-p[0]).norm()),1.)
        _,good = crossing.solve(x[:1,:2],x[:1,:2]*2,y[:1,:2])
        self.assertFalse(bool(good[0]))

    def test_metric_normal_equations(self):
        A,B,r = self.sample(19,5),self.sample(19,7,2),self.sample(19,7)
        J,delta = self.sample(19,3,2),self.sample(19,3)
        p = self.sample(19,3).softmax(1)
        G = self.sample(8,5)
        K = G.T@G
        weight = .52
        w,L = move.metric(A,K,12,B,r,J,delta,p,weight)
        def cost(coeff):
            z = A@coeff.view(2,-1).T
            diff = (J@z[:,:,None]).squeeze(2)-delta
            shift = diff-(p*diff).sum(1,keepdim=True)
            ridge = .01*A[:12].square().sum()/5
            smoothness = ((B@coeff.view(2,-1))@G.T).square().sum()/len(A)
            return .5*(((B@z[:,:,None]).squeeze(2)-r).square().sum()
                       +weight**2*(p*shift.square()).sum()+ridge*smoothness)
        g = torch.func.grad(cost)(w.flatten())
        torch.testing.assert_close(g,torch.zeros_like(g),atol=1.e-10,rtol=0.)
        H = torch.func.hessian(cost)(w.flatten())
        torch.testing.assert_close(L@L.T,H)

    def test_metric_invariant_to_renaming_coordinates(self):
        A,B,r = self.sample(12,4),self.sample(12,5,2),self.sample(12,5)
        J,delta = self.sample(12,3,2),self.sample(12,3)
        p = self.sample(12,3).softmax(1)
        K = torch.eye(4,dtype=A.dtype)
        Q = A.new_tensor([[2.,1.],[.5,3.]])
        w,_ = move.metric(A,K,12,B,r,J,delta,p,.2)
        v,_ = move.metric(A,K,12,B@Q,r,J@Q,delta,p,.2)
        torch.testing.assert_close(w,Q@v)

    def test_directional_inequality(self):
        w,L = torch.zeros(2,3,dtype=torch.double),torch.eye(6,dtype=torch.double)
        A = L[:2]
        target = A.new_tensor([.3,.5])
        step = move.adjust(w,L,A,target)
        torch.testing.assert_close(step.flatten()[:2],target/1.01)
        self.assertEqual(float(step.flatten()[2:].norm()),0.)
        torch.testing.assert_close(move.adjust(w,L,0.*A,target),w)

    def test_joined_codes_and_replayed_guards(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1)
            net = smooth(MoE_BottleneckNet(6,8,intrinsic_dim=2,n_experts=2).double(),5.)
        x = self.sample(60,6)
        ref = update(net,x,x.new_tensor(.05))
        with torch.no_grad():
            ref.moe.gate.gate.expert_embeddings.zero_()
        layers,log,audit = move.train(ref,x,[x[None]])
        self.assertEqual(len(audit),8)
        for r in audit:
            if r['tag']=='retain':
                self.assertEqual(r['added_bad']+r['added_errors'],0)
        for r in log:
            if r['tag']=='retain':
                self.assertLessEqual(r['mse'],1.+1.e-12)
                self.assertEqual(r['lost'],0)
        models = dict(base=ref,**{k:move.install(ref,v) for k,v in layers.items()})
        out = combined(models)
        same_cover(out,x,.7)
        for model in out.values():
            explicit(copy.deepcopy(model).float(),x.float(),.7)
        h = encode(ref,x)
        for k,e in enumerate(ref.moe.experts):
            def code(tag):
                return out[tag].moe.experts[k].encoder(h)
            self.assertEqual(code('sum').shape,(len(x),2))
            torch.testing.assert_close(code('half'),.5*(code('sum')+code('second')))
            for tag in out:
                z = self.sample(len(x),2)
                torch.testing.assert_close(out[tag].moe.experts[k].decoder(z),e.decoder(z))


if __name__=='__main__':
    unittest.main()
