"""Guard against crediting duplicated roots, missing ownership and inconsistent counts."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from handoff_report import account


class HandoffReport(unittest.TestCase):
    def setUp(self):
        self.row = dict(tag='center_fit',cutoff='0.0',pool=6,before=5,after=2,copies=4,
                        lost=3,gained=0,owned=1,lost_covered=2,lost_uncovered=1,
                        lost_accurate=1,accepted=1,disjoint=0,old_accurate=3,old_distinct=2,
                        old_uncovered=1)

    def test_one_parent_count_per_pair_and_at_most_two_copies(self):
        r = self.row
        account(r,r,r)
        for changes in [dict(copies=5),dict(accepted=2),dict(after=4),
                        dict(lost_uncovered=0),dict(old_uncovered=3)]:
            v = dict(r,**changes)
            with self.assertRaises(ValueError):
                account(v,r,v)

    def test_max_preserving_children_cannot_create_a_parent_pair(self):
        v = dict(self.row,after=3,gained=1)
        with self.assertRaises(ValueError):
            account(v,v,v)
        w = dict(v,tag='flow_fit')
        account(w,w,w)
        with self.assertRaises(ValueError):
            account(w,w,self.row)


if __name__=='__main__':
    unittest.main()
