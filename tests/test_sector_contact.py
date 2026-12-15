"""Fixed-chart collision comparisons on synthetic held-out intervals."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import sector_contact
    from join_collision import scan as baseline
    from sector_contact import compare, confirm, scan


class Project(nn.Module):
    def encode(self,x,t):
        return x/t


def model(shift=0.):
    net = nn.Module()
    net.autoencoder = Project()
    net.moe = nn.Module()
    gate = net.moe.gate = nn.Linear(3,2)
    gate.weight.data.zero_()
    gate.bias.data.copy_(torch.tensor([1.,-1.]))
    chart = nn.Module()
    chart.encoder = nn.Linear(3,2,bias=False)
    chart.encoder.weight.data.copy_(torch.eye(2,3))
    chart.encoder.weight.data[0,2] = shift
    net.moe.experts = nn.ModuleList([chart,chart])
    return net.double()


class TestSectorContact(unittest.TestCase):
    def setUp(self):
        self.tracks = torch.tensor([[[-1.,-1.,0.],[1.,1.,0.],[2.,2.,0.]],
                                    [[-1.,1.,3.],[1.,-1.,3.],[2.,-2.,3.]]],dtype=torch.double)

    def test_paired_counts_and_no_contacts(self):
        ref,empty = list(baseline([('start',model())],self.tracks,1.))
        a,b,c,d = list(scan([('difference',model()),('other',model(3.))],self.tracks,1.))
        for key in ('points','segments','pairs','chords','hermite','top'):
            self.assertEqual(a[key],ref[key])
            self.assertEqual(b[key],empty[key])
            self.assertEqual(d[key],empty[key])
        self.assertEqual((a['top_first'],a['top_second'],a['top_kept']),(0,3,1))
        self.assertAlmostEqual(a['top_distance'],3.)
        self.assertEqual((c['top'],c['lost'],c['top_lost'],c['recovered']),(0,1,1,0))

    def test_rescan_old_roots_independently_of_chord_screen(self):
        it = scan([('difference',model()),('same',model())],self.tracks,1.)
        next(it)
        next(it)
        with patch.object(sector_contact,'brackets',return_value=()):
            c = next(it)
        self.assertEqual((c['hermite'],c['lost'],c['recovered'],c['top_recovered']),(0,1,1,1))

    def test_top_and_all_are_distinct(self):
        def hit(d,owner):
            return dict(distance=d,both_top=owner)
        a = {(0,2):hit(.05,1),(0,3):hit(.07,1),(1,3):hit(.10,0)}
        b = {(0,2):hit(.05,1),(0,3):hit(.12,0),(1,4):hit(.10,1)}
        r = compare(b,a)
        self.assertEqual((r['kept'],r['lost'],r['new']),(2,1,1))
        self.assertEqual((r['top_kept'],r['top_lost'],r['top_new']),(1,1,1))
        self.assertEqual((r['over05'],r['over10'],r['top_over05'],r['top_over10']),(2,1,1,0))
        self.assertEqual((r['distance'],r['top_distance']),(.12,.10))

    def test_score_change_is_rejected_even_with_identical_top1(self):
        other = model()
        other.moe.gate.bias.data[0] += .01
        with self.assertRaisesRegex(ValueError,'scores'):
            list(scan([('difference',model()),('moved',other)],self.tracks,1.))

    def test_confirmation_requires_both_solvers_same_top_and_same_root(self):
        class Oracle:
            def check(self,net,k,row,unit):
                for p in ('dense','restart'):
                    row.update({p+'_valid':1,p+'_both_top':1,p+'_u':.2,p+'_v':.3})
                row.update(change)
        for change,wanted in [({},1),({'dense_both_top':0},0),({'restart_v':.301},0),
                              ({'dense_valid':0},0)]:
            self.assertEqual(confirm(Oracle(),None,0,{},1.)['confirmed'],wanted)
