"""Checks for routing changes near latent arc intersections."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from arc_access import feasibility
    from arc_gate import Penalty,basis,optimize,targets
    from arc_search import distinct


def group(n=1):
    k = torch.zeros(n,dtype=torch.long)
    p = torch.linspace(-1.,1.,6,dtype=torch.double).reshape(1,1,6,1).repeat(n,2,1,1)
    s = p.new_tensor([.1,0.,-.4]).repeat(n,2,6,1)
    return k,p,s,torch.zeros_like(s),None,None


def scores(h):
    return h[:,:3]


class ArcGateTests(unittest.TestCase):
    def test_distinct_preserves_different_pairs_and_multiple_roots(self):
        pairs = torch.tensor([[5,9],[1,7],[5,9],[5,9],[1,7]])
        t = torch.tensor([[.2,.3],[.2,.3],[.2,.3+1.e-9],[.2,.6],[.2,.3]],dtype=torch.double)
        torch.testing.assert_close(distinct(pairs,t),torch.tensor([0,1,3]))
        self.assertEqual(len(distinct(pairs[:0],t[:0])),0)

    def test_feasibility_checks_every_site_and_all_competitors(self):
        k,_,s,e,_,_ = group()
        e[0,0,4,1] = .051
        e[0,0,:,2] = .05
        s[0,0,1,1] = .8
        center,edge,gap,price = feasibility(k,s,e)
        self.assertEqual(center[0,0].tolist(),[False,True,True])
        self.assertEqual(edge[0,0].tolist(),[False,False,True])
        self.assertTrue(torch.isinf(price[0,0,:2]).all())
        self.assertAlmostEqual(float(gap[0,0,1,2]),1.2)
        self.assertAlmostEqual(float(price[0,0,2]),1.2)
        self.assertAlmostEqual(float(price[0,1,1]),.6)

    def test_targets_reject_switches_and_partial_substitutes(self):
        data = group(4)
        k,p,s,e,_,_ = data
        # The second side has the smaller worst-case cost across the six sites.
        s[0,0,5,0] = .4
        # Both alternatives fit, but a change of winner would add a switch.
        s[1,:,3,2] = .06
        # The third expert fits, but lowering only k cannot make it the winner.
        e[2,:,2,1] = .051
        # The required margin plus safety allowance exceeds the score budget.
        s[3,:,1,0] = .49
        r,side,j = targets(data,1.)
        self.assertEqual((r.tolist(),side.tolist(),j.tolist()),([0],[1],[1]))

    def test_basis_merges_centers_and_preserves_extent(self):
        train = torch.arange(30,dtype=torch.double)[:,None]
        arcs = train[:1].repeat(3,6,1)
        arcs[1,5] = 40.
        arcs[2] = 1.
        c,w,a = basis(train,arcs,torch.tensor([2,0,1]),3)
        torch.testing.assert_close(c,train[:2])
        torch.testing.assert_close(w,train.new_tensor([40.,22.]))
        torch.testing.assert_close(a,train.new_tensor([[1.,0.,1.],[0.,1.,0.]]))

    def test_penalty_is_pointwise_bounded_and_noise_attenuated(self):
        # h contains the ordinary gate features, x_t/t and the diffusion time.
        h = torch.tensor([[.1,.2,0.,2.,.99],[.1,.2,0.,2.,.2],[.1,.2,0.,3.,.99]],
                         dtype=torch.double)
        gate = Penalty(scores,h.new_tensor([[2.]]),h.new_tensor([1.]),
                       h.new_tensor([[0.,1.,6.]]),1.5)
        delta = gate(h)-scores(h)
        self.assertTrue(((delta<=0.)&(delta>=-1.5)).all())
        self.assertTrue((delta[:,0]==0).all())
        self.assertLess(delta[0,1],delta[1,1])
        self.assertLess(delta[0,1],delta[2,1])
        torch.testing.assert_close(gate(h),torch.cat([gate(v) for v in h.split(1)]))
        torch.testing.assert_close(gate(h.flip(0)),gate(h).flip(0))

    def test_empty_fit_is_identity(self):
        data = group()
        k,p,s,e,_,_ = data
        e[...,1:] = .2
        archive = p[0,0],s[0,0],e[0,0]
        params,stats = optimize(archive,data,None,2.,True,10)
        self.assertEqual(stats,dict(targets=0,kernels=0))
        torch.testing.assert_close(Penalty(scores,*params)(s[0,0]),s[0,0])

    def test_optimizer_only_penalizes_the_conflicting_expert(self):
        data = group()
        k,p,s,e,_,_ = data
        archive = p[0,0],s[0,0],e[0,0]
        roots = p[0,:,0],s[:,:,0],k
        for guard in (False,True):
            params,stats = optimize(archive,data,roots,2.,guard,50)
            self.assertEqual(stats,dict(targets=1,kernels=1))
            h = torch.cat([s[0,0],p[0,0],p.new_full((6,1),.99)],1)
            new = Penalty(scores,*params)(h)
            torch.testing.assert_close(new[:,1:],s[0,0,:,1:])
            self.assertTrue((new[:,1]-new[:,0]>.5).all())


if __name__=='__main__':
    unittest.main()
