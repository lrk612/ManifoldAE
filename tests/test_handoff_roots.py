"""Possible assignments, actual Top1 handoffs, and counting split charts."""
from itertools import product
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from handoff_bank import compatible,counts,evaluate
    from handoff_margins import direction_failures
    from handoff_roots import attribution,decisions


class Assignments(unittest.TestCase):
    def test_exit_causes_partition_failures_at_fixed_reconstructions(self):
        bad = torch.tensor([True,False,False,False])
        d = torch.tensor([[.8,0],[0,.5],[.25,0],[0,0]])
        p = torch.tensor([[2.,0],[0,1.],[.25,0],[0,.2]])
        wide = direction_failures(bad,d,p,.5)
        narrow = direction_failures(bad,d,p,1.)
        self.assertEqual(wide,dict(inaccurate=1,accurate_parent_exit=1,accurate_child_exit=0,failed=2))
        self.assertEqual(narrow,dict(inaccurate=1,accurate_parent_exit=1,accurate_child_exit=1,failed=3))

    def test_distinct_choices_against_enumeration(self):
        good = torch.tensor(list(product([False,True],repeat=6))).view(-1,2,3)
        expected = [any(a[i] and b[j] for i in range(3) for j in range(3) if i!=j)
                    for a,b in good.tolist()]
        self.assertEqual(compatible(good).tolist(),expected)

    def test_one_expert_per_arc_and_open_support(self):
        s = torch.zeros(2,2,6,3)
        e = torch.full_like(s,.2)
        e[:,0,:,0] = .05
        e[:,1,:,1] = .05
        # At the last sample a different label must take over on the second arc.
        e[0,1,-1,1:] = torch.tensor([.2,.05])
        # The same substitute works everywhere, but lies exactly on the boundary.
        s[1,1,-1,1] = -.5
        k = torch.zeros(2,dtype=torch.long)
        batch = evaluate(s,e,k,torch.tensor([.1,.2]))
        root,arc = [r for r in batch if not r['cutoff']]
        self.assertEqual((root['distinct'],root['live_distinct']),(2,2))
        self.assertEqual((arc['distinct'],arc['live_distinct'],arc['missing_any']),(1,0,1))
        self.assertEqual([r['n'] for r in batch if r['cutoff']==.1],[1,1])
        with self.assertRaises(ValueError):
            counts(s,e[:,:1],k)
        e[0,0,0,0] = torch.nan
        with self.assertRaises(ValueError):
            counts(s,e,k)

    def test_actual_handoff_and_sibling_duplicates(self):
        k = torch.zeros(8,dtype=torch.long)
        s0 = torch.tensor([1.,0.]).expand(8,2,2).clone()
        s0[6] = torch.tensor([0.,1.])
        first = decisions(s0,torch.zeros_like(s0),torch.arange(2),k)
        # Children 0 and 2 inherit parent 0. Exactly .5 excludes the other child.
        s = torch.tensor([[1.,0.,.5],[.5,0.,1.]]).repeat(8,1,1)
        s[1,:,1] = .8             # Accepted but overlapping in another label.
        s[2,0,1] = .8            # Backup covers one bad Top1.
        s[4,:,1] = 2.            # Same accurate owner on both sides.
        s[5,0,2] = s[5,1,0] = .8 # Both children retain this collision.
        s[6,1] = s[6,0]          # A newly introduced collision.
        e = torch.full_like(s,.05)
        e[2:4,0,0] = .051        # Only row 3 lacks an accurate backup.
        now = decisions(s,e,torch.tensor([0,1,0]),k)
        row = attribution(first,now,torch.arange(8)<7)
        self.assertEqual(row,dict(pool=7,before=6,after=2,lost=5,gained=1,
                                  copies=3,owned=1,lost_covered=4,lost_uncovered=1,
                                  lost_accurate=3,accepted=2,disjoint=1,
                                  old_accurate=4,old_distinct=3,old_uncovered=1))


if __name__=='__main__':
    unittest.main()
