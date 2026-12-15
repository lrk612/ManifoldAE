"""Numerical collision witnesses, including twisted seams and failed searches."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import island_roots as roots
    from transition import _native


class TestIslandRoots(unittest.TestCase):
    def test_native_coordinates_across_seams(self):
        for name in roots.SURFACES:
            n = 16
            x,_,_,_,faces,*_ = roots._mesh(name,n)
            f = faces[np.argmax(np.ptp(faces,axis=1))]
            q = np.stack([roots.parameters(name,n,f,b) for b in np.eye(3)])
            pts = _native(name,torch.from_numpy(q)).numpy()
            np.testing.assert_allclose(pts,x[f],atol=1.e-12)
            mid = roots.parameters(name,n,f,np.ones(3)/3)
            pt = _native(name,torch.from_numpy(mid[None])).numpy()[0]
            self.assertLess(np.linalg.norm(pt-pts.mean(0)),.08)

    def test_largest_pair_survives_limit(self):
        z = np.tile(np.array([[0.,0.],[1.,0.],[0.,1.]]),(3,1))
        x = np.c_[z,np.repeat([.0,.1,.4],3)]
        faces = np.arange(9).reshape(3,3)
        total,seeds = roots.starts(faces,z,x,1)
        self.assertEqual((total,len(seeds)),(3,1))
        d,ids,w = seeds[0]
        self.assertAlmostEqual(d,.4)
        a,b = [v@z[f] for f,v in zip(ids,w)]
        np.testing.assert_allclose(a,b)

    def test_fold_vs_diagonal_and_candidate_only(self):
        def read(q):
            z = np.stack(((q[:,0]-.5)**2,q[:,1]),1)
            return q,z,np.full(len(q),-.2),z
        pair = np.array([[.25,.5],[.749,.501]])
        row = roots.refine(pair,read,'torus','U',2.,192)
        self.assertEqual(row['confirmed'],1)
        self.assertAlmostEqual(row['distance'],.25)
        self.assertLess(row['z_distance'],1.e-10)
        self.assertEqual(roots.refine(pair,read,'torus','A',2.,192)['confirmed'],0)
        pair[1] = pair[0]
        self.assertEqual(roots.refine(pair,read,'torus','U',2.,192)['confirmed'],0)

    def test_unresolved_preserves_attempt_and_cap(self):
        mesh = roots._mesh('torus',roots.GRID)
        k = len(mesh[0])
        encoded = np.zeros(k),None,np.zeros((k,1,2)),None
        starts = [(1.,mesh[4][[0,1000]],np.ones((2,3))/3)]*4
        chart = dict(expert=0,domain='A',overlap_pairs=4,distance=1.)
        fail = dict(confirmed=0,valid=1,z_distance=.01)
        with patch.object(roots,'starts',return_value=(4,starts)), \
             patch.object(roots,'refine',return_value=fail) as refine:
            r = roots.verify(None,'torus',None,mesh,encoded,None,1.,chart,3)
            self.assertEqual((r['status'],r['attempts'],r['tried_pairs']),('unresolved',3,2))
            self.assertEqual(refine.call_count,3)

    def test_no_overlap_does_not_call_solver(self):
        with tempfile.TemporaryDirectory() as root,patch.object(roots,'location',return_value=Path(root)), \
             patch.object(roots,'model') as model:
            meta = dict(name='torus',mode='clean',seed=11,arm='difference')
            roots.table(Path(root)/'training.csv',[meta])
            roots.table(Path(root)/'charts.csv',[dict(**meta,domain=d,grid=192,overlap_pairs=0)
                                                  for d in ('A','U')])
            roots.run('temp','torus','clean',11,2)
            result = roots.rows(Path(root)/'roots.csv')
            model.assert_not_called()
            self.assertEqual([r['status'] for r in result],['no_overlap','no_overlap'])
            with self.assertRaises(FileExistsError):
                roots.run('temp','torus','clean',11,2)
