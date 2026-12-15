"""The route is evaluated after solving, on both endpoints of both ODE roots."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import flow_witness
    import weave_physical as audit


class Chart:
    def __init__(self,bias):
        self.bias = bias

    def encoder(self,h):
        return h[:,:2]

    def decoder(self,z):
        y = torch.nn.functional.pad(z,(0,62))
        y[:,0] += self.bias
        return y

    def __call__(self,h):
        z = self.encoder(h)
        return self.decoder(z),z


class TestWeavePhysical(unittest.TestCase):
    def setUp(self):
        self.proj = torch.eye(3,64,dtype=torch.double)
        self.tracks = SimpleNamespace(mean=np.zeros(3),sd=np.ones(3),projection=self.proj)
        prior = lambda h:h.new_tensor([0.,.7]).expand(len(h),-1)
        self.net = SimpleNamespace(moe=SimpleNamespace(experts=[Chart(0.),Chart(.019)],gate=prior),
                       autoencoder=SimpleNamespace(encode=lambda x,t:x/.99,decode=lambda y:y))
        self.params = {p:self.proj.new_tensor([1.,0.,1.]) for p in audit.POLICIES}
        w = self.proj.new_zeros(64,64)
        w[0,0] = 1.
        self.args = self.net,self.tracks,451198,1.,w,1.,self.params,0
        self.case = dict(first=0,second=2000,u=.4,v=.6)

    def test_prior_veto_is_not_a_failed_root(self):
        def segment(seed,i,local):
            self.assertEqual(seed,451198)
            return lambda f:np.array([0.,2*f-1,.16] if i else [2*f-1,0.,0.])
        def rhs(_,x):
            side = x[2]>.08
            return np.array([200.*~side,200.*side,np.zeros_like(x[2])])
        self.params['relative'][1] = 1.
        self.params['full'][1] = 2.
        with patch.object(audit,'segment',segment),patch.object(flow_witness,'rhs',rhs), \
                patch.object(audit,'evaluate',wraps=audit.evaluate) as solve:
            r, = audit.verify(*self.args,[self.case])
            self.assertEqual(solve.call_count,2)
        self.assertEqual(len(r),27)
        self.assertEqual(r['success'],1)
        self.assertAlmostEqual(r['dense_distance'],.16)
        self.assertAlmostEqual(r['restart_u'],.5)
        self.assertAlmostEqual(r['restart_v'],.5)
        self.assertEqual((r['metric_U'],r['metric_A']),(0,0))
        self.assertEqual((r['relative_U'],r['relative_A']),(1,0))
        self.assertEqual((r['full_U'],r['full_A']),(1,1))

    def test_both_integrations_and_all_four_points(self):
        r = dict(u=.1,v=.2,distance=.06,code_gap=1.e-12,angle=.4,decoded=1.e-12)
        sols = [r,r,r,dict(r,u=.10002),r,r,r,dict(r,angle=1.e-4)]
        def flow(seed,i,local):
            return lambda s:np.array([s,i,int(local)])
        def score(net,x,*_):
            self.assertEqual(x[:4,:3].tolist(),[[.1,0.,0.],[.2,2000.,0.],[.1,0.,1.],[.2,2000.,1.]])
            prior = x.new_zeros(16,2)
            prior[3,1] = .5
            prior[9,1] = .2
            return prior,None,None,None,torch.zeros_like(prior)
        with patch.object(audit,'segment',flow),patch.object(audit,'evaluate',side_effect=sols), \
                patch.object(audit,'diagnose',score):
            data = audit.verify(*self.args,[self.case]*4)
        self.assertEqual([r['success'] for r in data],[1,0,1,0])
        for p in audit.POLICIES:
            self.assertEqual([r[p+'_U'] for r in data],[0,0,1,0])
            self.assertEqual([r[p+'_A'] for r in data],[0,0,0,0])

    def test_cutoffs_and_empty_workload(self):
        self.assertEqual(audit.verify(*self.args,[]),[])
        ok = dict(u=.1,v=.2,distance=.06,code_gap=1.e-12,angle=.4,decoded=1.e-12)
        for key,limit in [('u',1.e-6),('v',1.-1.e-6),('distance',1.e-5),('code_gap',1.e-10),
                          ('angle',1.e-4),('decoded',1.e-8)]:
            self.assertFalse(audit.physical(dict(ok,**{key:limit})))
