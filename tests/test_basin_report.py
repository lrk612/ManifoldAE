"""Small counterexamples for cover selection, fold recovery and paired draws."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from basin_report import check_samples,check_stages,DRAWS
    from basin_run import schedule
    from basin_fold import symmetric_pair


class TestReport(unittest.TestCase):
    def test_reuse_only_within_phase(self):
        pool = [dict(valid=1,trial=i,stress=i,local=abs(3-i),diffusion=abs(i-3),clean=abs(i-1))
                for i in range(8)]
        jobs = list(schedule('lorenz',1,11,pool))
        for task,count in [('basinFit',5),('basinDraw',2),('basinReset',2),
                           ('basinRefDraw',1),('basinExposure',2),('basinBridge',2)]:
            self.assertEqual(sum(job[1]==task for job in jobs),count)
        self.assertEqual({job[6] for job in jobs if job[1]=='basinReset'},{3})
        self.assertFalse(any(job[1]=='basinDraw' and job[5]=='clean' for job in jobs))

    def test_paired_sampling(self):
        records = [dict(n='5000',steps='100',mode=m,draw=d,initial=str(d),w1=.12,
                        hard_delta=0.,soft_delta=0.,switch=.8)
                   for m in ('hard','soft') for d in DRAWS]
        cache = {}
        check_samples(records,cache,'model')
        for field,value in (('mode','soft'),('initial','mismatch'),('switch',.79),
                            ('w1',float('nan')),('soft_delta',.01)):
            with self.assertRaises(ValueError):
                check_samples([dict(records[0],**{field:value}),*records[1:]],cache,'model')

    def test_parent_budget(self):
        meta = dict(observations='o',gate='g',steps=0,head_steps=0,selected=0,
                    parent_delta=0.,before_k=1,before_gate='g',k=1)
        stages = [dict(meta,stage='quarter'),dict(meta,stage='island',k=2,selected=1,
                                                head_steps=2000,steps=3000,gate='new')]
        screens = [[dict(expert=0,selected=i)] for i in range(2)]
        check_stages(meta,stages,screens)
        for arg in (dict(gate='changed'),dict(steps=3000),dict(k=2)):
            with self.assertRaises(ValueError):
                check_stages(meta,[dict(stages[0],**arg),stages[1]],screens)

    def test_fold_with_a_rotated_null_direction(self):
        basis = np.array([[3.,4.],[-4.,3.]])/5
        def code(x):
            a,b = (x@basis.T).T
            return np.stack((a+.3*b**3,b**2),axis=1)
        p = symmetric_pair(code,np.zeros(2),basis,.01)
        self.assertGreater(np.linalg.norm(p[0]-p[1]),.019)
        np.testing.assert_allclose(*code(p),atol=1.e-11)
