"""Independent checks for affine projection, transfer pairs and subspace diagnostics."""
import itertools
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1] / 'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from core.model import MoE_BottleneckNet
    from project_last import project,repair
    from held_pairs import pair_stats
    from subspace_shift import audit
    from direction_probe import angles


class ProjectionTests(unittest.TestCase):
    def test_rotated_secant(self):
        u = np.array([2.,0.])
        v = np.array([0.,1.])
        gain,cosine = angles(u,v)
        self.assertEqual((gain,cosine),(.5,0.))
        rho = np.linalg.norm(v-u)/np.linalg.norm(u)
        self.assertAlmostEqual(rho**2,1+gain**2-2*gain*cosine)
        self.assertEqual(angles(u,np.zeros_like(u)),(0.,None))

    def test_nearest_change_in_metric(self):
        # For a single output and h=(1,1), moving W by one unit under
        # metric diag(1,4) splits the update in the ratio 4:1.
        w = np.zeros((2,1))
        q = np.diag([1.,.25])
        h = np.ones(2)
        project(w,q,h,np.array([1.5]),.5)
        np.testing.assert_allclose(w[:,0],[.8,.2])
        before = w.copy()
        project(w,q,h,np.array([1.]),.5)
        np.testing.assert_array_equal(w,before)
        with self.assertRaises(ValueError):
            project(w,q,np.zeros(2),np.array([1.]),.5)

    def test_only_change_readout_on_success(self):
        with torch.random.fork_rng(devices=[]):
            net = MoE_BottleneckNet(1,intrinsic_dim=1,n_experts=1).double()
            net.autoencoder.encode = lambda x,t:nn.functional.pad(x/t,(0,63))
            net.moe.experts[0].forward = lambda h:(h,h[:,:1])
            net.autoencoder.decoder = nn.Sequential(nn.Linear(64,1)).double()
            net.autoencoder.decoder[0].weight.data.zero_()
            net.autoencoder.decoder[0].bias.data.zero_()
        original = {k:v.clone() for k,v in net.state_dict().items()}
        x = torch.tensor([[-1.],[0.],[1.]],dtype=torch.double)
        fail = repair(net,x,.2,limit=0)
        self.assertGreater(fail[-1]['remaining'],0)
        for k,w in net.state_dict().items():
            self.assertTrue(torch.equal(w,original[k]))
        success = repair(net,x,.2)
        self.assertEqual(success[-1]['remaining'],0)
        self.assertLess(success[-1]['rho'],1.)
        self.assertLessEqual(success[-1]['error'],.05)
        for k,w in net.state_dict().items():
            if not k.startswith('autoencoder.decoder.'):
                self.assertTrue(torch.equal(w,original[k]))

    def test_all_nonduplicate_pairs_across_blocks(self):
        x = torch.tensor([[0.,0.],[1.,1.],[2.,1.],[2.,1.],[2.,3.],[2.,4.]],dtype=torch.double)
        z = x[:,:1]
        r = x.square()/4.
        expected = dict(train=[],test=[],cross=[])
        for i,j in itertools.combinations(range(len(x)),2):
            dist = (x[i]-x[j]).norm()
            if dist>0:
                key = 'train' if j<3 else ('test' if i>=3 else 'cross')
                expected[key].append((float((r[i]-r[j]).norm()/dist),float((z[i]-z[j]).norm()/dist)))
        for block in [1,2,4,16]:
            data = pair_stats(x,r,z,3,block)
            for key,values in expected.items():
                self.assertEqual(data[key+'_pairs'],len(values))
                self.assertEqual(data[key+'_bad'],sum(v>=1 for v,_ in values))
                self.assertEqual(data[key+'_flat'],sum(t==0 for _,t in values))
                self.assertAlmostEqual(data[key+'_rho'],max(v for v,_ in values))
                self.assertAlmostEqual(data[key+'_min_slope'],min(t for _,t in values))

    def test_split_center_and_training_scale(self):
        with torch.random.fork_rng(devices=[]):
            plane = torch.tensor([[-1.,0.,0.],[1.,0.,0.],[0.,-1.,0.],[0.,1.,0.]])
            parts = dict(train=plane,test=plane+torch.tensor([0.,0.,2.]))
            rows = list(audit(parts,1,2.,'cpu'))
        tests = {r['rank']:r for r in rows if r['split']=='test'}
        self.assertAlmostEqual(tests[2]['mean_shift'],1/np.sqrt(3))
        self.assertAlmostEqual(tests[2]['train_rmse'],1/np.sqrt(3))
        self.assertLess(tests[2]['self_rmse'],1e-5)
        self.assertEqual(tests[3]['train_rmse'],0.)
        self.assertIsNone(tests[2]['tail_rmse'])
