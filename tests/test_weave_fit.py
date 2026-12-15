"""Unit tests for learned calibration and overlap preservation."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import weave_fit as m
    import weave_run


class TestWeave(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(41)
        def draw(k):
            return torch.rand((160,k),generator=g,dtype=torch.double)
        self.obs = draw(4)
        self.prior = draw(5)*3
        self.r = draw(5)*.065

    def test_graph_energy(self):
        features = torch.stack((m.penalty(self.r),m.small(self.r)),2)
        prob = self.prior.softmax(1)
        graph = m.neighbors(self.obs)
        gram = m.stiffness(graph,prob,features)
        self.assertGreater(float(torch.linalg.eigvalsh(gram).min()),0.)
        shift = features[:,:1]+self.obs[:,:2,None].transpose(1,2)
        torch.testing.assert_close(m.stiffness(graph,prob,features+shift),gram)
        a,b,_ = graph
        v = self.r[0,:2]
        d = (features[a]-features[b])@v
        w = (prob[a]*prob[b]).sqrt()
        s = (d-(w*d).sum(1,keepdim=True)/w.sum(1,keepdim=True)).square()
        torch.testing.assert_close(v@gram@v,(w*s).sum(1).mean()*len(prob))

    def test_calibration_and_symmetry(self):
        t = m.learn(self.obs,self.prior,self.r,self.r)
        p = torch.tensor([4,0,1,3,2])
        u = m.learn(self.obs,self.prior[:,p],self.r[:,p],self.r[:,p])
        for name,v in t.items():
            self.assertTrue(v[0]>=1 and v[1]>=0 and 0<v[2]<=1)
            torch.testing.assert_close(v,u[name])
        s = {k:m.scores(self.prior,self.r,v) for k,v in t.items()}
        for parent,name in [('relative','wide'),('graph','full')]:
            self.assertTrue(torch.equal(s[parent].argmax(1),s[name].argmax(1)))
            self.assertGreaterEqual(int((m.gap(s[name])<.5).sum()),int((m.gap(s['metric'])<.5).sum()))
        basis = torch.stack((m.penalty(self.r),m.small(self.r)),2)
        mat = m.stiffness(m.neighbors(self.obs),s['metric'].softmax(1),basis)
        target = (s['metric']-(self.r/.0125).square()).softmax(1)
        for name in ('relative','graph'):
            v = (t[name]-t['metric'])[:2]
            grad = ((target-s[name].softmax(1))[:,:,None]*basis).sum((0,1))+v
            if name=='graph':
                grad += mat@v
            self.assertTrue((grad>=-1.e-5).all() and (grad*v).abs().max()<1.e-5)

    def test_dead_zone(self):
        r = self.r[:,:2]*0.+.001
        r[:,0] = .023
        p = r*0.
        p[:,0] = .4
        params = m.learn(self.obs,p,r,r)
        for policy in ('metric','gain','tilt'):
            self.assertTrue((m.scores(p,r,params[policy]).argmax(1)==0).all())
        for policy in ('relative','graph','wide','full'):
            self.assertTrue((m.scores(p,r,params[policy]).argmax(1)==1).all())
        self.assertEqual(m.widen(p*10,p),1.)
        with self.assertRaises(ValueError):
            m.learn(self.obs,p,r,-r)

    def test_manifest(self):
        sizes = (49,18,18,168,31,18,18,18,49,24,11,18,18)
        self.assertEqual(len(weave_run.TAGS),len(sizes))
        for tag,n in zip(weave_run.TAGS,sizes):
            jobs = list(weave_run.jobs(tag,'archive'))
            self.assertEqual(n,len(jobs))
            self.assertEqual(n,len({weave_run.stem(t) for t in jobs}))
