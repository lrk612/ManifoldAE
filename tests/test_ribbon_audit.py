"""Audit crossing support and trajectory counters for the bounded-gate experiment."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from ribbon_eval import memberships
    from ribbon_relax import restrict
    from ribbon_report import consistency,edge


class RibbonAuditTests(unittest.TestCase):
    def test_two_ends_open_boundary_and_temperature_control(self):
        s = torch.tensor([[[0.,.0],[0.,.5]],[[1.,.7],[.1,.5]],[[1.,0.],[1.,.99]],
                          [[.4,.1],[.9,1.]]],dtype=torch.double)
        k = torch.tensor([0,0,0,1])
        active,narrow,owned = memberships(s,k)
        self.assertEqual(active.tolist(),[False,True,True,True])
        self.assertEqual(narrow.tolist(),[False,False,True,True])
        self.assertEqual(owned.tolist(),[False,False,True,False])
        tight,_,winner = memberships(s*1.25,k)
        self.assertTrue(torch.equal(tight,narrow))
        self.assertTrue(torch.equal(winner,owned))

    def test_guarded_prefix(self):
        walls = tuple(torch.arange(13) for _ in range(6))
        for n in (0,5,13):
            self.assertTrue(all(len(a)==n for a in restrict(walls,n)))
        for n in (-1,14):
            with self.assertRaises(ValueError):
                restrict(walls,n)

    def test_change_counts_and_soft_mass_have_different_denominators(self):
        base = dict(active=9,total=20,owned=4)
        r = dict(active=8,narrow=6,owned=5,total=20,removed=3,added=2,handoff=2,
                 top_removed=1,top_added=2,mass=9.5,old_mass=6.)
        consistency(r,base)
        for change in [dict(narrow=4),dict(added=1),dict(handoff=4),dict(top_removed=0),
                       dict(old_mass=9.1),dict(mass=5.),dict(total=21)]:
            with self.assertRaises(ValueError):
                consistency({**r,**change},base)

    def test_switch_populations(self):
        score = dict(K=4,d=2,n=300,switches=25,support=302,overlap=2,soft=.02,hard=.02,
                     soft_check=1.e-7,noisy_check=1.e-7)
        r = dict(switches=25,brackets=30,interrupted=1,valid=29,failed=3,outside=2,
                 inaccurate=2,eq_error=1.e-9,coarse_changes=28,coarse_thin=3,coarse_excess=.013)
        edge(r,score,4)
        for change in [dict(interrupted=0),dict(failed=1),dict(coarse_changes=24),dict(coarse_thin=29)]:
            with self.assertRaises(ValueError):
                edge({**r,**change},score,4)


if __name__=='__main__':
    unittest.main()
