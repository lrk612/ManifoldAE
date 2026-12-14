"""Paired draws and precision audits on small, independent CSV fixtures."""
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import chord_frame_report as chord
    from scale_report import draws


def write(path,records):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f,fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


class ScaleReportTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_draws_use_the_matching_seed_and_tag(self):
        for seed,value in [(9201,.3),(9202,.1)]:
            row = dict(name='ks',K=4,seed=seed)
            write(self.root/'studyBN/ks'/f'{seed}.csv',[
                dict(row,tag='screen',soft_w1=.2,hard_w1=.25),
                dict(row,tag='base',soft_w1=value,hard_w1=.35)])
        data = list(draws(self.root,'ks','ks',4,('base','screen'),'BN',[9201,9202]))
        screen = {r['seed']:r for r in data if r['tag']=='screen'}
        self.assertAlmostEqual(screen['9201']['soft_delta'],-.1)
        self.assertAlmostEqual(screen['9202']['soft_delta'],.1)
        self.assertAlmostEqual(screen['9202']['hard_delta'],-.1)

    def test_reject_unpaired_draws(self):
        base = dict(name='ks',K=4,seed=9201,tag='base',soft_w1=.2,hard_w1=.3)
        for change in (None,dict(tag='base'),dict(seed=9202),dict(K=8),dict(soft_w1='nan')):
            with self.subTest(change=change):
                records = [base] if change is None else [base,dict(base,tag='screen') | change]
                write(self.root/'studyBN/ks/9201.csv',records)
                with self.assertRaises(ValueError):
                    list(draws(self.root,'ks','ks',4,('base','screen'),'BN',[9201]))

    def precision_data(self):
        scores = []
        for high,low,split in [('BU','BQ','standard'),('BV','BR','extra')]:
            rows = [dict(name='ks',K=4,d=2,split=split,tag=tag,n=5,edges=4,switches=1,
                         fixed=1,retained=1,fail=0,side_max=.02,gap_max=.01,
                         transition_c1_max=.3,soft_check=0,noisy_check=0) for tag in chord.TAGS]
            scores.extend(dict(r,case='ks',study=high) for r in rows)
            sides = [dict(split=split,tag=r['tag'],policy=p,side_max=.02,gap_max=.01)
                     for r in rows for p in ('line','hermite')]
            for study in (high,low):
                folder = self.root/('study'+study)/'ks'
                write(folder/'boundary.csv',sides)
                write(folder/'charts.csv',[dict(expert=0,train_support=5)])
            if low=='BR':
                next(r for r in rows if r['tag']=='chord')['side_max'] += 3.e-7
            write(self.root/('study'+low)/'ks/scores.csv',rows)
        return scores

    @patch.object(chord,'CASES',{'ks':4})
    def test_native_failure_is_reported_but_precise_failure_blocks(self):
        scores = self.precision_data()
        audit = chord.precision(self.root,scores)
        self.assertEqual(len(audit),2*len(chord.TAGS))
        self.assertEqual([(r['study'],r['tag']) for r in audit if r['native_rejected']],
                         [('BR','chord')])
        self.assertFalse(any(r['precise_rejected'] for r in audit))
        scores[0]['gap_max'] += 3.e-7
        with self.assertRaisesRegex(ValueError,'Unresolved chord precision'):
            chord.precision(self.root,scores)

    @patch.object(chord,'CASES',{'ks':4})
    def test_reject_changed_double_precision_probe(self):
        scores = self.precision_data()
        write(self.root/'studyBQ/ks/charts.csv',[dict(expert=0,train_support=4)])
        with self.assertRaisesRegex(ValueError,'Changed double-precision reference'):
            chord.precision(self.root,scores)


if __name__=='__main__':
    unittest.main()
