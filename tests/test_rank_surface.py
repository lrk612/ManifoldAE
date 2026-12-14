"""Calibrate rank residuals independently of learned chart geometry."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from rank_surface import SCALES,local_pairs,summarize
    from topology import _mesh


class RankSurfaceTests(unittest.TestCase):
    def test_fixed_anchors_and_annuli_without_reversed_duplicates(self):
        x = torch.from_numpy(_mesh('circle',512)[0])
        p = local_pairs(x,24)
        torch.testing.assert_close(p,local_pairs(x,24))
        torch.testing.assert_close(p[0,:,0],p[1,:,0])
        self.assertEqual(len(p[0,:,0].unique()),24)
        self.assertEqual(len(p.reshape(-1,2).sort(1).values.unique(dim=0)),48)
        for s,ij in zip(SCALES,p):
            d = (x[ij[:,0]]-x[ij[:,1]]).norm(dim=1)
            self.assertTrue(((d-s).abs()<=.25*s).all())

    def test_no_silent_replacement_of_missing_neighbors(self):
        x = torch.zeros(100,3,dtype=torch.double)
        for n in (0,2,101):
            with self.assertRaises(ValueError):
                local_pairs(x,n)

    def test_circle_has_exact_nonzero_curvature_residual(self):
        x,v = [torch.from_numpy(a) for a in _mesh('circle',512)[:2]]
        rows = summarize('circle',x,v,x,local_pairs(x,12))
        self.assertEqual([(r['scale'],r['k']) for r in rows],
                         [(s,k) for s in SCALES for k in (0,16,64)])
        for r in rows:
            c = r['dist']
            self.assertEqual((r['n'],r['d']),(12,1))
            self.assertAlmostEqual(r['tail'],c/6**.5,places=7)
            self.assertAlmostEqual(r['pair'],c/2,places=7)
            self.assertAlmostEqual(r['normal'],c/2,places=7)
            self.assertAlmostEqual(r['turn'],c*(1.-.25*c*c)**.5,places=7)
            self.assertAlmostEqual(r['extra'],0.,places=7)
            self.assertLess(r['err'],1.e-7)
            self.assertGreater(r['gap16'],r['gap64'])

    def test_plane_has_no_directional_conflict(self):
        coords = torch.linspace(-.08,.08,9,dtype=torch.double)
        x = torch.cartesian_prod(coords,coords,coords[:1])
        basis = torch.eye(3,dtype=x.dtype)[:,:2].expand(len(x),-1,-1)
        for r in summarize('plane',x,basis,x,local_pairs(x,6)):
            for field in ('tail','pair','normal','turn','extra','err'):
                self.assertLess(abs(r[field]),1.e-7)
                self.assertLess(abs(r.get(field+'90',0.)),1.e-7)


if __name__=='__main__':
    unittest.main()
