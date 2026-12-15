"""CPU checks of training-cover scores and paired selection, without fitting networks."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import basin_scan as scan
    import cover
    from basin_fit import choice


def scores():
    return [dict(name='torus',data_seed='1',seed='11',k='4',trial=str(i),valid=str(int(i!=1)),
                 anchors=f'{i} 9 15 21',stress=str(abs(i-2.5)),local=str(abs(i-4)),
                 clean=str(abs(i-5)),diffusion=str(abs(i-4))) for i in range(8)]


class TestBasinScan(unittest.TestCase):
    def test_probe_matches_direct_leave_one_out_affine_ridge(self):
        rng = np.random.default_rng(19)
        h = rng.normal(size=(17,5))+4
        h = np.c_[h,h[:,2],np.ones(len(h))]
        z = rng.normal(size=(len(h),2))+[3.,-5.]
        # Use the same chart scale after each deletion. Do not penalize the intercept.
        a = h-h.mean(0)
        design = np.c_[np.ones(len(a)),a/np.linalg.norm(a)]
        penalty = np.diag([0.]+[1.e-4]*h.shape[1])
        direct = []
        for i,row in enumerate(design):
            keep = np.arange(len(h))!=i
            x = design[keep]
            direct.append(row@np.linalg.solve(x.T@x+penalty,x.T@z[keep]))
        np.testing.assert_allclose(scan.probe(h,z),direct,atol=1.e-10,rtol=1.e-10)

    def test_risk_uses_distinct_indices_and_rms_of_upper_tail(self):
        z = np.repeat(np.arange(9.),5)[:,None]
        x = np.zeros_like(z)
        x[:5,0] = [0,2,4,5,10]
        # Five tied points per group. The largest ceil(.05*45) radii are 10,10,8.
        self.assertAlmostEqual(scan.risk(x,z),np.sqrt((100+100+64)/3))
        self.assertEqual(scan.risk(np.zeros_like(x),z),0.)
        self.assertEqual(scan.risk(np.eye(8),np.zeros((8,1))),np.sqrt(2.))

    def test_inspect_matches_cover_stress_on_the_same_landmarks(self):
        x = np.indices((15,15)).reshape(2,-1).T.astype(float)
        adj,_ = scan.graph(x,8)
        dist,anchors = scan.centers(x,adj,2,11,False)
        rows = scan.inspect(x,{'clean':x,'diffusion':2*x},1,adj,dist,anchors)
        best = dist.min(1)
        self.assertEqual(sum(r['owners'] for r in rows),len(x))
        for j,r in enumerate(rows):
            ids = np.flatnonzero(dist[:,j]-best<np.quantile(best,.9)/3)
            self.assertGreater(len(ids),64)
            self.assertEqual((r['valid'],r['members'],r['anchor']),(1,len(ids),anchors[j]))
            self.assertAlmostEqual(r['stress'],cover.stress(adj,ids,anchors[j],1),places=12)
            self.assertAlmostEqual(r['clean'],r['diffusion'])

    def test_paired_winners_ignore_invalid_trials_and_break_ties_by_index(self):
        pool = scores()
        pool[1].update(stress='0',local='-1',clean='-1',diffusion='-1')
        for mode,probe in (('clean',5),('diffusion',4)):
            self.assertEqual(scan.winners(pool,mode),dict(first=0,stress=2,local=4,probe=probe))
            row,anchors,arms = choice(pool,'torus',1,11,mode,4)
            self.assertIs(row,pool[4])
            self.assertEqual(anchors,[4,9,15,21])
            self.assertEqual(arms,'local_probe' if mode=='diffusion' else 'local')
            self.assertEqual(choice(pool,'torus',1,11,mode,4,reset=True)[2],'reset')

    def test_invalid_pool_pairing_and_reset_are_rejected(self):
        pool = scores()
        for bad in (pool[:-1],pool[::-1],[dict(pool[0],valid='0'),*pool[1:]]):
            with self.assertRaises(ValueError):
                choice(bad,'torus',1,11,'clean',4)
        for args in [('torus',1,11,'bad',4),('torus',1,11,'clean',7),
                     ('torus',1,11,'clean',5,True),('torus',2,11,'clean',4)]:
            with self.assertRaises(ValueError):
                choice(pool,*args)
        with self.assertRaises(ValueError):
            choice([*pool[:-1],dict(pool[-1],name='circle')],'torus',1,11,'clean',4)
        pool[4]['anchors'] = '1 2 3 3'
        with self.assertRaises(ValueError):
            choice(pool,'torus',1,11,'clean',4)
