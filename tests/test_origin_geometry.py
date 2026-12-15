"""Test the null directions, denominators and normal perturbation protocol."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import topology
    from origin_eval import split_gain, representation
    from origin_geometry import _opportunities
    from origin_noise import evaluate, tangential
    from origin_probe import robustness
    from origin_switch import SplitDenoiser
    import origin_witness
    from core.phase2 import sampling_prediction


class OriginGeometry(unittest.TestCase):
    def test_normal_spaces_have_separate_per_direction_denominators(self):
        q = torch.linalg.qr(torch.randn(8,8,dtype=torch.double)).Q
        j = torch.diag(q.new_tensor([2.,2.,3.,3.,3.,5.,5.,5.])) @ q.T
        gains = split_gain(j[None],q[None,:,:2],q[:,:5])
        torch.testing.assert_close(torch.tensor(gains),torch.tensor([2.,3.,5.]))
        with self.assertRaises(ValueError):
            split_gain(j[None],q[None,:,:2],q[:,:2])

    def test_h_scale_cancels_and_physical_frame_uses_correct_lift(self):
        class Identity:
            def encode(self,x,t):
                return 7*x/t

            def decode(self,h):
                return h/7
        for name in topology.SYSTEMS:
            row = representation(Identity(),name,17,n=8)
            for key in ('secant_rmse','stretch_rmse','inverse_c1','p1_nrmse'):
                self.assertLess(row[key],1e-12)
            self.assertAlmostEqual(row['native_ratio'],1.)
            self.assertAlmostEqual(row['ambient_ratio'],1.)
            self.assertEqual(row['pairs'],64*63//2)

    def test_signed_normal_perturbations_do_not_change_tangent_coordinates(self):
        class Mixture:
            def expert_outputs(self,h):
                return h[:,None],h.new_ones((len(h),1))

        def unit(x):
            return x/x.norm(dim=-1,keepdim=True)
        base = SimpleNamespace(encode=lambda x,t:x/t, decode=unit)
        net = SimpleNamespace(autoencoder=base,moe=Mixture())
        for name in ('circle','sphere'):
            row = robustness(net,name,1,n=12)
            self.assertEqual(row['changes'],0)
            self.assertEqual(row['probes'],2*144)
            self.assertLess(row['normal_gain'],1.e-6)
        base.decode = lambda x:x
        row = robustness(net,'klein',1,n=8)
        self.assertEqual(row['probes'],4*64)
        self.assertAlmostEqual(row['normal_gain'],1.)
        self.assertAlmostEqual(row['hard'],.02)

    def test_disjoint_pairs_include_shared_edge_correction(self):
        for name in topology.SYSTEMS:
            mesh = topology._mesh(name,7)
            cells = mesh[2] if name=='circle' else mesh[4]
            for c in (cells,cells[::2],cells[:0]):
                ref = sum(set(a).isdisjoint(b) for i,a in enumerate(c) for b in c[:i])
                self.assertEqual(_opportunities(c),ref)

    def test_paired_noise_changes_only_the_normal_part(self):
        torch.manual_seed(123)
        x,eps = torch.randn(2,27,6,dtype=torch.double)
        basis = torch.linalg.qr(torch.randn(27,6,2,dtype=torch.double)).Q
        along = tangential(eps,basis)
        torch.testing.assert_close(tangential(along,basis),along)
        torch.testing.assert_close(tangential(eps-along,basis),torch.zeros_like(eps))
        def identity(u,t,hard=False):
            return u/t, u.new_ones(len(u),1,1)
        m = evaluate(identity,x,basis,eps)
        self.assertEqual(m['normal_flips'],0)
        self.assertAlmostEqual(m['soft_full']**2,m['soft_tangent']**2+m['soft_normal']**2)
        self.assertAlmostEqual(m['soft_full'],m['hard_full'])

    def test_edge_indices_allow_the_full_audit_grid(self):
        edges = topology._mesh('torus',256)[2]
        self.assertEqual(edges.dtype,np.int64)
        self.assertEqual(int(edges.max()),65535)

    def test_sampler_only_calls_one_branch_per_time_step(self):
        class Late(torch.nn.Module):
            switch_time = .75
            def forward(self,x,t,hard=False):
                return x+int(hard),t[:,:,None]
        net = SplitDenoiser(lambda x,t:-x,Late())
        x = torch.ones(3,2)
        for value,expected in [(.2,-1.),(.75,2.),(.99,2.)]:
            y,gate = sampling_prediction(net,x,x.new_full((3,1),value),net.switch_time,True)
            torch.testing.assert_close(y,expected*x)
            self.assertEqual(gate is None,value<net.switch_time)

    def test_witness_refines_coordinates_and_requires_both_routings(self):
        def evaluate(net,q,lift,name,k):
            uv = np.asarray(q).reshape(-1,2)
            x = np.stack([np.cos(2*np.pi*uv[:,0]),np.sin(2*np.pi*uv[:,0]),uv[:,1]],axis=1)
            code = uv.copy()
            if net=='fold':
                code[:,0] = (uv[:,0]-.45)**2
            return x,code,np.full(len(uv),1. if net!='outside' else -1.),x
        with patch.object(origin_witness,'evaluate',evaluate):
            q = origin_witness.match('fold','open',None,'torus',0,16)
            x,z,_,_ = evaluate('fold',q,None,'torus',0)
            self.assertGreater(np.linalg.norm(x[0]-x[1]),.25)
            self.assertLess(np.linalg.norm(z[0]-z[1]),1e-10)
            with self.assertRaises(ValueError):
                origin_witness.match('fold','outside',None,'torus',0,16)
