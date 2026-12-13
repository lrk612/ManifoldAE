"""Independent linear systems, the diagnostic update and unordered graph coordinates."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from encoder_fit import equations, solution, update, noisy_features, noisy_observations
    from stationarity_check import step
    from path_fit import path_scores


class InverseTests(unittest.TestCase):
    def test_normal_equations_match_explicit_design(self):
        rng = torch.Generator().manual_seed(5)
        for d in (1,2,4):
            def draw(*shape):
                return torch.randn(*shape,generator=rng,dtype=torch.double)
            a,t,v = draw(12,5),draw(12,7,d),draw(12,7)
            design = torch.einsum('ndj,nk->ndjk',t,a).reshape(84,-1)
            lhs,rhs = equations(a,t,v)
            torch.testing.assert_close(lhs,design.T@design/12)
            torch.testing.assert_close(rhs,design.T@v.flatten()/12)
            torch.testing.assert_close(solution((lhs,rhs),0.),torch.linalg.lstsq(design,v.flatten()).solution)

    def test_oblique_normal_component(self):
        # Training points on the horizontal axis cannot identify the second
        # coefficient of z=x+2*y from their reconstruction errors alone.
        obs = torch.tensor([[1.,0.],[0.,0.],[-1.,0.]],dtype=torch.double)
        a = torch.cat([obs,obs.new_ones((len(obs),1))],1)
        t = obs.new_tensor([[1.],[0.]]).expand(len(a),2,1)
        axes = torch.eye(2,dtype=obs.dtype)
        df = torch.eye(3,dtype=obs.dtype)[:2,None,:].expand(2,len(a),3)
        w = obs.new_tensor([[1.,2.,0.]])
        args = a,t,obs,obs,axes,df,w,1.
        value = update(*args,'value',1.e-9)
        self.assertEqual(float(value.norm()),0.)
        for key in ('joint','derivative'):
            new = w+update(*args,key,1.e-9)
            torch.testing.assert_close(new,w.new_tensor([[1.,0.,0.]]),atol=1.e-5,rtol=0.)

    def test_diagnostic_step_and_rejected_overshoot(self):
        z = torch.tensor([[1.],[.01]],dtype=torch.double)
        x = z.new_tensor([[1.2,3.],[1.,2.]])
        def decode(q):
            return torch.cat([q.square(),q*0],1)
        y,adj,code,tangent = step(decode,z,x)
        self.assertLess(float((adj[0]-x[0]).norm()),float((y[0]-x[0]).norm()))
        torch.testing.assert_close(code[1],z[1])
        torch.testing.assert_close(adj,decode(code))
        torch.testing.assert_close(tangent,(x[:,0]-y[:,0]).square())

    def test_path_scores_remain_in_observation_order(self):
        points = torch.tensor([[3.,4.],[0.,0.],[3.,0.]])
        ids = torch.tensor([1,2,0])
        self.assertEqual(path_scores(points,ids).ravel().tolist(),[7.,0.,3.])

    def test_noisy_prior_draws_and_weighting(self):
        x = torch.tensor([[2.,3.],[4.,5.]],dtype=torch.double)
        net = SimpleNamespace(autoencoder=SimpleNamespace(encode=lambda y,t:y),
                              moe=SimpleNamespace(gate=lambda h:h))
        state = torch.get_rng_state()
        probes = noisy_features(net,x,.2,17)
        second = noisy_features(net,x,.2,31)
        self.assertTrue(torch.equal(state,torch.get_rng_state()))
        self.assertFalse(torch.equal(probes[0],second[0]))
        torch.testing.assert_close(probes,noisy_features(net,x,.2,17))
        a,p = noisy_observations(probes,1,lambda h:h)
        self.assertEqual(a.shape,(4,3))
        torch.testing.assert_close(a[:,-1],torch.ones_like(p))
        prob = probes[0].softmax(1)[:,1]
        torch.testing.assert_close(p,prob/prob.sum())
        # A zero-displacement term shrinks the fitted change at noisy sites.
        t = x.new_ones((len(a),1,1))
        lhs,rhs = equations(a,t,x.new_ones((len(a),1)))
        keep = equations(a,t*(len(a)*p[:,None,None]).sqrt(),x.new_zeros((len(a),1)))[0]
        old = a@solution((lhs,rhs),1.e-5)
        new = a@solution((lhs+keep,rhs),1.e-5)
        self.assertLess(float(p@new.square()),float(p@old.square()))
