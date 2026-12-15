"""A repeated source search must agree, even when the corrected head has no collision."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import echo_rank_report as rank


class TestRankReport(unittest.TestCase):
    def setUp(self):
        self.name = 'klein_1_11_diffusion_3'
        self.fold = rank.reference('fold')[self.name]
        self.pairs = rank.reference('cases')[self.name]
        self.meta = {k:self.fold[0][k] for k in (*rank.KEYS,'cohort')}
        self.meta['stem'] = self.name
        self.training = [dict(changed=0,same_model=1,same_head=1) for _ in self.fold]
        self.result = dict(head_fold=[],head_cases=[])

    def search(self,arm,change=None):
        def read(file):
            ref = self.fold if file.name=='fold.csv' else self.pairs
            batch = [r.copy() for r in ref]+[dict(r,arm=arm) for r in ref]
            if change is not None:
                change(file,batch)
            return batch
        with patch.object(rank,'rows',read):
            rank.search(self.result,Path(arm),self.meta,self.training,self.fold,self.pairs)

    def test_repeated_reference_and_witness(self):
        self.search('center')
        self.search('ring')
        self.assertEqual(len(self.result['head_fold']),3*len(self.fold))
        self.assertEqual([v['arm'] for v in self.result['head_cases']],['source','center','ring'])
        self.assertTrue(all(v['cohort']=='witness' for v in self.result['head_fold']))

    def test_source_and_old_input_are_checked(self):
        for part,key in [('fold.csv','probes'),('cases.csv','margin0'),('cases.csv','dx')]:
            def corrupt(file,batch):
                if file.name==part:
                    batch[0 if part=='fold.csv' else -1][key]='999'
            with self.subTest(field=key),self.assertRaises(ValueError):
                self.search('ring',corrupt)

    def test_fold_needs_rank_loss_and_two_distinct_inputs(self):
        r, = [r for r in self.fold if r['collision']=='1']
        for key,value in [('singular','0'),('sigma','.1'),('x_distance','0'),('both_top','0')]:
            with self.subTest(field=key),self.assertRaises(ValueError):
                rank.validate_fold(dict(r,**{key:value}))
