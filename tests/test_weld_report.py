"""Integrity checks for the fixed-gate chart comparisons."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from weld_report import change,fits,pair_counts,soft


def counts(tag,expert=0,**kwargs):
    r = dict(tag=tag,expert=str(expert),pairs=10,n=5,before=3,after=3,lost=0,
             rescued=0,errors=1,new_errors=0,fixed=0)
    return {k:str(v) for k,v in {**r,**kwargs}.items()}


class TestWeldReport(unittest.TestCase):
    def test_bad_counts_despite_same_net_change(self):
        for args in [(3,3,4,4,8),(3,3,2,2,4),(3,3,1,0,5),(2,1,-1,0,3)]:
            with self.assertRaises(ValueError):
                change(*args)

    def test_nonempty_domains_can_differ_between_splits(self):
        rows = [counts('base'),counts('safe',after=2,rescued=1)]
        out = list(pair_counts(rows,('base','safe'),2,False))
        self.assertEqual(out[1]['after'],2)
        with self.assertRaises(ValueError):
            list(pair_counts(rows,('base','safe'),2,True))

    def test_one_loss_and_one_repair_do_not_cancel(self):
        rows = [counts('base'),counts('safe',lost=1,rescued=1)]
        self.assertEqual(list(pair_counts(rows,('base','safe'),1,False))[1]['lost'],1)
        with self.assertRaises(ValueError):
            list(pair_counts(rows,('base','safe'),1,True))

    def test_mismatched_support(self):
        for other in [counts('fit',pairs=8),counts('fit',expert=1),
                      counts('fit',errors=2),counts('fit',n=6)]:
            with self.assertRaises(ValueError):
                list(pair_counts([counts('base'),other],('base','fit'),2,False))

    def test_mesh_must_not_have_ties(self):
        r = dict(tag='fit',expert='0',n='8',d='2',centers='2',before='.2',ties='1',contacts='1')
        with self.assertRaises(ValueError):
            list(fits([r],['fit'],1,2,mesh=True))
        self.assertEqual(next(fits([r],['fit'],1,2))['step'],1)

    def test_nonfinite_soft(self):
        for value in ('nan','inf','-.01','.01'):
            with self.assertRaises(ValueError):
                soft(dict(soft_check='0',noisy_check=value))
