"""Independent reference for the two-endpoint, score-constrained handoff lower bound."""
from itertools import product
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from reserve_budget import price
    from reserve_report import capacity,switches


class BudgetTest(unittest.TestCase):
    def test_two_sides_against_enumeration(self):
        rng = torch.Generator().manual_seed(70)
        for K in (2,3,5):
            raw = torch.randint(25,(53,2,K),generator=rng).double()/2.
            err = torch.randint(10,(53,2,K),generator=rng).double()/100.
            k = torch.randint(K,(len(err),),generator=rng)
            need = price(raw,err,k)
            for n,(s,e,b) in enumerate(zip(raw.tolist(),err.tolist(),k.tolist())):
                best = float('inf')
                for i,j in product(range(K),repeat=2):
                    if e[0][i]>.05 or e[1][j]>.05:
                        continue
                    for side,winner in enumerate((i,j)):
                        if winner==b:
                            continue
                        cost = max(max(s[0])-s[0][i],max(s[1])-s[1][j],
                                   s[side][b]+.5-s[side][winner])
                        best = min(best,cost)
                self.assertEqual(float(need[n]),best)
            # Adding a different constant at each endpoint changes no gaps.
            torch.testing.assert_close(need,price(raw+torch.tensor([[[9.],[-8.]]]),err,k))

    def test_second_site_must_also_reconstruct(self):
        s = torch.tensor([[[3.,3.],[9.,0.]]],dtype=torch.double)
        k = torch.tensor([0])
        e = s.new_tensor([[[.05,.05],[.051,.05]]])
        self.assertEqual(float(price(s,e,k)),9.)
        e[0,1,1] = .051
        self.assertTrue(torch.isinf(price(s,e,k)).all())

    def test_budget_boundary_and_forbidden_source(self):
        s = torch.tensor([[[8.,.5],[9.,.5]]],dtype=torch.double)
        k = torch.tensor([0])
        e = torch.zeros_like(s)
        self.assertEqual(float(price(s,e,k)),8.)
        e[:,:,1] = .051
        self.assertTrue(torch.isinf(price(s,e,k)).all())

    def test_invalid_scores_and_errors(self):
        s = torch.ones(3,2,4)
        k = torch.arange(3)
        for args in ((s[:2],s,k),(s,-s,k),(s*float('nan'),s,k),(s,s,k+2)):
            with self.assertRaises(ValueError):
                price(*args)

    def test_capacity_accounts_for_lost_pairs(self):
        r = dict(roots=20,uncovered=2,forced=1,bad=3,lost=1,rescued=5,
                 point_max=.051,pair_max=.06,pair_p95=.04)
        b = dict(roots=20,bad=7)
        capacity(r,b)
        for change in (dict(lost=0),dict(roots=19),dict(point_max=.07),dict(uncovered=3)):
            with self.assertRaises(ValueError):
                capacity({**r,**change},b)

    def test_contacts_count_union_not_sum(self):
        a = dict(tag='abc',split='demo',K=4,d='2',switches=8,tie=16,interrupted=0,
                 soft=.012,hard=.015,soft_check=0.,noisy_check=0.)
        b = dict(tag='abc',split='demo',switches=8,brackets=10,valid=10,interrupted=0,
                 failed=4,inaccurate=2,outside=3,eq_error=1.e-12)
        switches(a,b,4)
        for change in (dict(valid=9),dict(failed=2),dict(failed=6),dict(switches=9)):
            with self.assertRaises(ValueError):
                switches(a,{**b,**change},4)


if __name__=='__main__':
    unittest.main()
