"""Normal probes must separate curvature from the ambient observation lift."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import basin_normal as audit


class TestBasinNormal(unittest.TestCase):
    def test_single_point_final_block(self):
        base = SimpleNamespace(encode=lambda a,t:a/t,decode=lambda h:h)
        moe = SimpleNamespace(gate=lambda h:h[:,:1],experts=[lambda h:(h,None)])
        mesh = audit.topology._mesh('circle',257)
        with patch.object(audit.topology,'_mesh',return_value=mesh):
            r = audit.measure(SimpleNamespace(autoencoder=base,moe=moe),'circle')
        self.assertEqual(r['n'],257)
        self.assertAlmostEqual(r['hard_t_error'],0.)

    def test_nonorthogonal_lift_preserves_projected_tangents(self):
        lift = torch.eye(6,dtype=torch.double)[:,:4]
        lift[:,0] += 3*lift[:,2]
        lift[:,1] *= 2
        basis = torch.eye(4,dtype=torch.double)[:,:2].expand(3,-1,-1)
        frame = audit.frame(lift,basis)
        torch.testing.assert_close(frame.mT@frame,torch.eye(6,dtype=torch.double).expand_as(frame))
        tangent = frame[:,:,:2]
        torch.testing.assert_close(tangent@(tangent.mT@(lift@basis)),lift@basis)
        torch.testing.assert_close(lift.T@frame[:,:,4:],lift.new_zeros(3,4,2))
        self.assertTrue(torch.equal(frame,audit.frame(lift,basis)))
        lift[:,3] = lift[:,0]
        with self.assertRaises(ValueError):
            audit.frame(lift,basis)

    def test_projection_kills_only_external_directions(self):
        matrix = audit.topology.ManifoldDataset('klein',seed=31,high_dim=64).projection_matrix
        q = torch.linalg.qr(torch.from_numpy(matrix).double()).Q
        base = SimpleNamespace(encode=lambda a,t:a,decode=lambda h:(h@q)@q.T/.99)
        moe = SimpleNamespace(gate=lambda h:h[:,:1],experts=[lambda h:(h,None)])
        r = audit.measure(SimpleNamespace(data_seed=31,autoencoder=base,moe=moe),'klein')
        self.assertEqual((r['n'],r['d'],r['q_dim'],r['n_dim'],r['w_dim'],r['w_probes']),(4096,2,4,2,60,2))
        for axis in ('t','n','w'):
            self.assertAlmostEqual(r[f'h_{axis}_gain'],.99)
        self.assertAlmostEqual(r['hard_t_gain'],1.)
        self.assertAlmostEqual(r['hard_n_ratio'],1.)
        self.assertAlmostEqual(r['hard_w_ratio'],0.)
        self.assertAlmostEqual(r['hard_t_error'],0.)

    def test_clean_winners_and_rms_over_all_points(self):
        # Opposite points on the circle have distinct winners with gains 1 and 2.
        base = SimpleNamespace(encode=lambda a,t:a/t,decode=lambda h:h)
        moe = SimpleNamespace(gate=lambda h:torch.stack((h[:,0],-h[:,0]),1),
                              experts=[lambda h:(h,None),lambda h:(2*h,None)])
        r = audit.measure(SimpleNamespace(autoencoder=base,moe=moe),'circle')
        self.assertEqual((r['n'],r['d'],r['n_dim'],r['w_dim']),(4096,1,1,62))
        for axis in ('t','n','w'):
            self.assertAlmostEqual(r[f'h_{axis}_gain'],1.)
            self.assertAlmostEqual(r[f'hard_{axis}_gain'],2.5**.5)
        self.assertAlmostEqual(r['hard_t_error'],.5**.5)
