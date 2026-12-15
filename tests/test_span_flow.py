"""Small physical paths with both hidden transitions and a third-chart interruption."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import span_flow as flow


class Gate(nn.Module):
    def forward(self,x):
        t = x[:,0]
        return torch.stack((.5-t,t-.5,torch.full_like(t,.1)),1)


class Branch(nn.Module):
    def __init__(self,factor):
        super().__init__()
        self.factor = factor

    def forward(self,x):
        return self.factor*x,x


class Line:
    projection = torch.eye(2,dtype=torch.double)

    def grid(self,n):
        return self.at(None,torch.arange(n+1).double()/n)[None]

    def at(self,path,frame,velocity=False):
        v = torch.stack((torch.ones_like(frame),torch.zeros_like(frame)),1)
        x = v*frame[:,None]
        return (x,v) if velocity else x


class TestSpanFlow(unittest.TestCase):
    def test_grandchildren_and_endpoint_failures(self):
        child = SimpleNamespace(parents=torch.tensor([0,1,0]),k=2,original=Gate())
        gate = SimpleNamespace(parents=torch.tensor([0,1,2,2]),k=3,original=child)
        parents = flow.lineage(gate,4)
        self.assertEqual(parents.tolist(),[0,1,0,0])
        s = torch.eye(4)[torch.tensor([[0,3,2],[1,1,0]])]
        err = torch.zeros_like(s)
        err[0,1,2] = .055
        err[1,2,0] = .12
        row,_,fail = flow.inspect(s,err,parents)
        self.assertEqual(fail.tolist(),[[False,True],[False,True]])
        self.assertEqual((row['child_switches'],row['parent_switches'],row['fail']),(2,1,2))
        self.assertEqual((row['covered'],row['overlap'],row['unavailable']),(5,0,0))
        gate.parents[3] = 3
        with self.assertRaises(ValueError):
            flow.lineage(gate,4)

    def test_true_ties_and_occluded_coarse_pair(self):
        gate = Gate()
        win = gate(Line().at(None,torch.arange(17).double()/16)).argmax(1)[None]
        items,levels = flow.brackets(win)
        self.assertEqual(len(items),3)
        base = SimpleNamespace(encode=lambda x,t:x/.99,decode=lambda h:h)
        net = SimpleNamespace(autoencoder=base,moe=SimpleNamespace(experts=[Branch(1.),Branch(1.),Branch(2.)]))
        rows = flow.ties(net,Line(),gate,torch.arange(3),1.,items)
        coarse = flow.summarize(rows,levels[1][0])
        self.assertEqual(coarse,dict(valid=0,interrupted=1,tie_fail=0))
        self.assertEqual(rows[int(levels[1][0])]['third'],2)
        for n in (4,8,16):
            ids,counts = levels[n]
            self.assertEqual(counts,dict(hidden=0,compound=0,missed=0))
            row = flow.summarize(rows,ids)
            self.assertEqual((row['valid'],row['tie_fail']),(2,2))
            self.assertAlmostEqual(row['tie_gap_max'],.6)
            self.assertAlmostEqual(row['velocity_gap_max'],1.)
            self.assertAlmostEqual(rows[int(ids[0])]['frame'],.4)
            self.assertAlmostEqual(rows[int(ids[1])]['frame'],.6)

    def test_excursion_between_equal_winners(self):
        win = torch.zeros(2,17,dtype=torch.long)
        win[0,3:7] = 1
        win[1] = 2
        items,levels = flow.brackets(win)
        self.assertEqual(len(items),2)
        self.assertEqual(levels[1][1],dict(hidden=2,compound=0,missed=2))
        self.assertEqual(levels[4][1],dict(hidden=0,compound=0,missed=0))
        self.assertEqual(items[:,0].tolist(),[0,0])

    def test_pair_original_frames_before_refining(self):
        track = Line()
        track.original = track.grid(1)
        base = SimpleNamespace(encode=lambda x,t:x/.99,decode=lambda h:h)
        net = SimpleNamespace(autoencoder=base,moe=SimpleNamespace(
            experts=[Branch(1.),Branch(1.),Branch(1.)],gate=Gate()))
        w = torch.eye(2,dtype=torch.double)
        ref = dict(weight=flow.digest(w),observations=flow.digest(track.original))
        for side in ('before_','after_'):
            ref.update({side+k:v for k,v in dict(covered=2,overlap=2,double_ok=2,
                        bad=0,points=4,switches=1,inside=0,fail=0).items()})
        args = net,track,torch.arange(3),w,torch.tensor(1.),1.,ref
        summary,ties = flow.audit(*args)
        self.assertEqual((len(summary),len(ties)),(8,6))
        self.assertEqual([r['valid'] for r in summary],[0,2,2,2]*2)
        self.assertEqual(summary[-1]['changed'],0)
        ref['before_switches'] = 2
        with self.assertRaises(ValueError):
            flow.audit(*args)
