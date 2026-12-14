"""Check the evaluation-only orbit solver on known transverse crossings."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import numpy as np
import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import arc_orbit as orbit
    from arc_search import pack


TIMES = np.arange(3)*.01


def run(seed,k):
    # The horizontal path meets two vertical paths upon dropping coordinate 3.
    def dense(times):
        s = 100*times
        if k==0:
            return np.stack([s,0*s,0*s])
        x,y = (.25,s-1.75) if k==1 else (1.625,s-.375)
        return np.stack([0*s+x,y,k+y**2])
    return SimpleNamespace(sol=dense,y=dense(TIMES))


def rhs(_,state):
    _,y,z = state
    return 100*np.stack([z==0,z>0,2*y])


class ArcOrbitTests(unittest.TestCase):
    def setUp(self):
        proj = np.zeros((64,3),dtype=np.float32)
        proj[0,0],proj[1,1],proj[-1,2] = 1.,1.,3.
        self.ds = SimpleNamespace(projection_matrix=proj)
        raw = np.stack([run(1,k).y.T for k in range(10)])
        self.packed = pack([torch.from_numpy(raw@proj.T)])
        self.gate = Mock(side_effect=AssertionError('No gating during root refinement.'))
        expert = SimpleNamespace(encoder=lambda x:x[:,:2],
                                 decoder=lambda z:torch.nn.functional.pad(z,(0,62)))
        self.net = SimpleNamespace(autoencoder=SimpleNamespace(encode=lambda x,t:x/t,decode=lambda x:x),
                                   moe=SimpleNamespace(experts=[expert,expert],gate=self.gate))

    def test_reject_training_before_integration(self):
        with patch.object(orbit,'train_stats') as stats:
            for seed in (None,'train','20261207',20261207):
                with self.assertRaises(ValueError):
                    orbit.orbits(self.ds,seed,*self.packed[:2])
            stats.assert_not_called()

    def test_refined_times_and_observations_ignore_gate(self):
        # Edge IDs differ from vertex IDs after the first trajectory. The pair
        # [0,4] misses, and one duplicate straddles the 1024-row batch boundary.
        pair = torch.tensor([[0,3]]*1023+[[0,4],[0,3],[1,4]])
        t = torch.full(pair.shape,.5,dtype=torch.double)
        cache = [(pair,t),(pair[:0],t[:0])]
        with patch.multiple(orbit,TIMES=TIMES,trajectory=run,rhs=rhs,train_stats=lambda ds:(0.,1.)):
            updated,logs,points = orbit.evaluate_orbits(self.net,self.packed,cache,self.ds,1,.5)
        self.gate.assert_not_called()
        self.assertEqual([(r['expert'],r['starts'],r['converged'],r['roots']) for r in logs],
                         [(0,1026,1025,2),(1,0,0,0)])
        for key in ('code_gap_max','decoded_max'):
            self.assertLess(logs[0][key],1.e-11)
            self.assertIsNone(logs[1][key])
        self.assertAlmostEqual(logs[0]['distance_min'],1.5)
        self.assertAlmostEqual(logs[0]['distance_max'],3.)
        torch.testing.assert_close(updated[0][0],torch.tensor([[0,3],[1,4]]))
        torch.testing.assert_close(updated[0][1],t.new_tensor([[.25,.75],[.625,.375]]))
        expected = t.new_zeros(4,64)
        expected[:,0] = t.new_tensor([.25,.25,1.625,1.625])
        expected[:,63] = t.new_tensor([0.,3.,0.,6.])
        torch.testing.assert_close(points[0],expected,atol=1.e-11,rtol=0.)
        self.assertEqual(points[1].shape,(0,64))
        self.assertEqual(updated[1][0].shape,(0,2))

    def test_reject_wrong_orbit(self):
        self.packed[0][-1,0] += .1
        with patch.multiple(orbit,TIMES=TIMES,trajectory=run,train_stats=lambda ds:(0.,1.)):
            with self.assertRaises(AssertionError):
                orbit.orbits(self.ds,1,*self.packed[:2])


if __name__=='__main__':
    unittest.main()
