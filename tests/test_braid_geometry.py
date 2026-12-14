"""Alignment, paired controls and displacement of chart crossings."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from braid_bank import nearest,windows
    from braid_geom import align,at,axis,flip,matched,offsets,risk
    from braid_shift import adjacent,compare
    from separator_rank import keys


class Alignment(unittest.TestCase):
    def test_common_interval_with_nonuniform_speeds(self):
        lines = torch.tensor([[[[0.,0.],[1.,0.],[4.,0.]],
                               [[1.,1.],[2.,1.],[5.,1.]]]])
        good,t,cos = align(lines,4)
        self.assertTrue(good.item())
        self.assertEqual(cos.item(),1.)
        torch.testing.assert_close(t,torch.tensor([[[.5,2/3,5/6,1.],[0.,.5,2/3,5/6]]]))
        p = at(lines,t)
        torch.testing.assert_close(p[...,0],torch.arange(1.,5.).expand(1,2,4))
        torch.testing.assert_close(offsets(p,axis(lines)[0]),torch.tensor([0.,1.]).expand(1,4,2))

    def test_rejected_edges(self):
        # Reversal, zero chord, repeated projection, backtracking, 5% overlap, disjoint.
        x = torch.tensor([[20.,10.,0.],[1.,1.,1.],[0.,0.,20.],[0.,21.,20.],
                          [19.,29.,39.],[21.,31.,41.],[18.,28.,38.]])
        s = torch.stack([torch.tensor([0.,10.,20.]).expand_as(x),x],1)
        good,t,_ = align(torch.stack([s,torch.zeros_like(s)],-1))
        self.assertEqual(good.tolist(),[False]*6+[True])
        self.assertTrue(torch.isfinite(t).all())

    def test_latent_alignment_exposes_clock_mismatch(self):
        x = torch.tensor([[[[0.,0.],[1.,0.],[2.,0.]],
                           [[0.,1.],[1.,1.],[2.,1.]]]])
        z = torch.tensor([[[[0.,0.],[1.,1.],[2.,0.]],
                           [[0.,.3],[.2,1.3],[2.,.3]]]])
        good,_,d,_,_,_,flags = windows(x,z,.25)
        self.assertTrue(good.item())
        self.assertAlmostEqual(d.item(),.25)
        self.assertEqual(flags.tolist(),[[False,False,True]])
        self.assertFalse(windows(x[:,[0,0]],z,.25)[0].item())

    def test_plane_orientation_and_strict_sign(self):
        z = torch.tensor([[[[0.,0.],[1.,0.],[2.,0.]],[[0.,1.],[1.,-2.],[2.,1.]]]])
        for p in (z,z.flip(1),z.flip(-1)+3.):
            self.assertTrue(flip(offsets(p,axis(p)[0])).item())
            self.assertAlmostEqual(risk(p).item(),1.)
        z[:,1,1,1] = 0.
        self.assertFalse(flip(offsets(z,axis(z)[0])).item())
        self.assertEqual(risk(z).item(),0.)
        with self.assertRaises(ValueError):
            flip(torch.ones(1,5,3))

    def test_blocked_nearest_excludes_time_neighbors(self):
        mid = torch.tensor([0.,.1,.3,.8,1.6,3.7,7.4])[:,None]
        ids = torch.tensor([0,1,2,3,5,6,7])
        expected = set()
        for i in range(len(mid)):
            valid = [j for j in range(len(mid)) if abs(int(ids[i]-ids[j]))>1]
            j = min(valid,key=lambda j:float(abs(mid[i]-mid[j])))
            expected.add(tuple(sorted((i,j))))
        for block in (1,3,20):
            self.assertEqual(nearest(mid,ids,1,block).tolist(),list(map(list,sorted(expected))))

    def test_stratified_draw_without_replacement(self):
        groups = torch.tensor([[0,-1],[1,1],[0,-1],[0,1],[1,1],[0,-1],[1,-1]])
        flags = torch.tensor([True,False,True,False,True,False,False])
        ix = matched(flags,groups,41)
        torch.testing.assert_close(ix,matched(flags,groups,41))
        self.assertEqual(len(ix.unique()),len(ix))
        self.assertCountEqual(groups[ix].tolist(),groups[flags].tolist())
        self.assertEqual(len(matched(flags&False,groups)),0)
        with self.assertRaises(ValueError):
            matched(flags.long(),groups)


def ids(*rows):
    v = torch.tensor(rows,dtype=torch.long).reshape(-1,3)
    return keys(v[:,0],v[:,1:],12)


class Displacement(unittest.TestCase):
    def test_maximum_matching_and_chart_identity(self):
        lost = ids((0,2,8),(0,2,6))
        # Only the first lost pair can match (2,9). Both can match (2,7).
        self.assertEqual(adjacent(lost,ids((0,2,7),(0,2,9)),12),2)
        self.assertEqual(adjacent(lost,ids((0,2,7),(1,2,9)),12),1)
        self.assertEqual(adjacent(lost,ids((0,2,10)),12),0)
        self.assertEqual(adjacent(lost,ids(),12),0)
        with self.assertRaises(ValueError):
            adjacent(lost.repeat(2),ids((0,2,7)),12)

    def test_selected_new_crossings_are_counted(self):
        before = ids((0,2,7),(0,3,10),(1,2,7))
        after = ids((0,2,8),(0,1,5),(1,7,2))
        selected = ids((0,2,7),(1,2,7),(0,1,5))
        self.assertEqual(compare(before,after,selected,12),
                         dict(n=3,before=3,after=3,marked=2,remaining=2,
                              eliminated=1,lost=2,new=2,adjacent=1))
