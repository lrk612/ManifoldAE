"""Check fresh root counts, matched drift, and unchanged gate diagnostics."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import edge_report as report


def record(**fields):
    return {k:str(v) for k,v in fields.items()}


def roots():
    base = record(split='train',tag='base',expert=0,parts=4,buffer=.5,n=3,starts=6,
                  hermite=4,verified=4,inside=3,owned=2,half=3,half_still=3,half_shift=0,
                  half_new_edge=0,two=3,two_still=3,two_shift=0,two_new_edge=0,
                  pushed=0,separated=0,gap=0.)
    moved = dict(base,tag='span',half='2',half_still='0',half_shift='.6',half_new_edge='1',
                 two_still='0',two_shift='1.6',two_new_edge='2',pushed='3',separated='1',gap='.1')
    return [dict(row,expert=k) for k in ('0','1') for row in (base,moved)]


def aggregate(data):
    return list(report.roots(data,['train'],['base','span'],2,4))


def score(tag,**changes):
    base = record(split='val_bursts',tag=tag,K=4,d=2,points=8988,edges=8560,
                  fixed=5,retained=5,switches=5,added=0,both=4,fail=1,interrupted=1,
                  tie=8,tie_fail=1,support=8992,overlap=4,shared=8,shared_fail=2,
                  soft_check=0.,noisy_check=1.e-7)
    return dict(base,**record(**changes))


def scores(row):
    return report.scores([score('base'),row],['val_bursts'],['base',row['tag']],4)


class EdgeReportTests(unittest.TestCase):
    def test_expert_totals_keep_distinct_drift_radii(self):
        before,after = aggregate(roots()[::-1])
        self.assertEqual((before['n'],after['n'],after['half'],after['two']),(6,6,4,6))
        self.assertEqual((after['half_new_edge'],after['two_new_edge']),(2,4))
        self.assertAlmostEqual(after['half_shift'],1.2)
        self.assertAlmostEqual(after['two_shift'],3.2)

    def test_mismatched_controls_and_impossible_counts(self):
        for key,value in [('n',4),('parts',8),('buffer',.6),('half',4),('two',1),
                          ('half_new_edge',3),('two_still',4),('half_shift',1.01),
                          ('two_shift',6.01),('gap','nan'),('separated',4),('owned',4)]:
            data = roots()
            data[1][key] = str(value)
            with self.subTest(key=key),self.assertRaises(ValueError):
                aggregate(data)
        data = roots()
        data[0]['half_still'] = '2'
        with self.assertRaises(ValueError):
            aggregate(data)
        with self.assertRaises(ValueError):
            aggregate(roots()[:-1])

    def test_stationary_matches_have_their_own_drift_limit(self):
        data = roots()
        data[1].update(half_still='1',half_shift='.500001',two_still='1',two_shift='2.500001')
        self.assertEqual(aggregate(data)[1]['half_still'],1)
        # A stationary match contributes at most 1e-6. Self-matches must be exact.
        for index,field,value in ((1,'half_shift','.500002'),(1,'two_shift','4.000002'),
                                  (0,'half_shift','1e-9'),(0,'two_shift','1e-9')):
            edited = list(data)
            edited[index] = dict(data[index],**{field:value})
            with self.subTest(index=index,field=field),self.assertRaises(ValueError):
                aggregate(edited)

    def test_unchanged_gate_with_same_total_but_different_switches(self):
        for changes in (dict(retained=4,added=1),dict(overlap=5,support=8993),
                        dict(interrupted=2,tie=6),dict(shared=6)):
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                scores(score('motion',**changes))

    def test_protected_overlap_counts_cannot_change(self):
        self.assertEqual(len(scores(score('motion',tie_fail=0,shared_fail=1))),2)
        for tag in ('fence','inner','guided'):
            self.assertEqual(len(scores(score(tag))),2)
            for changes in (dict(tie_fail=0),dict(shared_fail=3)):
                with self.subTest(tag=tag,changes=changes),self.assertRaises(ValueError):
                    scores(score(tag,**changes))

    def test_trace_requires_colocated_intersections_on_paired_samples(self):
        data = []
        for tag,at in [('base',50),('span',108)]:
            for side in (0,1):
                for tick in range(-10,137):
                    d = (tick-at)/100.
                    data.append(record(tag=tag,side=side,expert=1,time=tick/100.,
                                       first=.5,last=1.08,z1=d if side else 0.,z2=0. if side else d,
                                       frame=30+side*5,drift=.58,sine=1.,changed=2,eligible=1))
        self.assertEqual(len(report.trace(data)),588)
        for index,field,value in ((0,'expert','2'),(-1,'time','1.37'),(-29,'z1','.001'),
                                  (-29,'z2','nan'),(0,'drift','inf')):
            edited = list(data)
            edited[index] = dict(data[index],**{field:value})
            with self.subTest(field=field),self.assertRaises(ValueError):
                report.trace(edited)


if __name__=='__main__':
    unittest.main()
