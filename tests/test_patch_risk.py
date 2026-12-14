"""Check crossing labels and the denominator for newly failed secants."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import patch_risk as risk


class Obs(nn.Module):
    def encode(self,x,t):
        return x/t


class Scores(nn.Module):
    def forward(self,h):
        return torch.stack([torch.zeros_like(h[:,1]),h[:,1]],1)


def model():
    net = nn.Module()
    net.autoencoder = Obs()
    net.moe = nn.Module()
    net.moe.gate = Scores()
    e = nn.Module()
    e.encoder = lambda h:h[:,:1]
    net.moe.experts = nn.ModuleList([e])
    return net


class RiskTests(unittest.TestCase):
    def test_cached_edges_and_strict_domain(self):
        x = torch.tensor([[-1.,0.],[1.,0.],[-1.,.2],[1.,.2],[-1.,.5],[1.,.5]],dtype=torch.double)
        ids = torch.tensor([0,2,4])
        ij = torch.tensor([[0,1],[0,2]])
        t = x.new_full((2,2),.5)
        cfg = (model(),0,ids,risk.stencil(x,ids,5))
        self.assertEqual(risk.retained(*cfg,(ij,t)).tolist(),[[0,2]])
        self.assertEqual(risk.retained(*cfg,(ij[:0],t[:0])).shape,(0,2))
        t[0,0] = .1
        with self.assertRaises(ValueError):
            risk.retained(*cfg,(ij,t))

    def test_switch_and_root_endpoints(self):
        # Frames 1 and 2 do not form an edge. Frame 2 is outside chart zero.
        use = torch.tensor([[1,0],[1,1],[0,1],[1,1],[1,0],[1,0]],dtype=torch.bool)
        owner = torch.tensor([0,0,1,1,0,0])
        flags,opposite = risk.events(use,owner,0,torch.tensor([0,2,3,4]),torch.tensor([[0,2],[2,0]]))
        self.assertEqual(flags['shared'].tolist(),[0,1,1,0,0])
        self.assertEqual(flags['switch'].tolist(),[0,0,1,1,0])
        self.assertEqual(flags['root'].tolist(),[1,1,1,0,0])
        self.assertEqual(opposite.tolist(),[[0,2],[1,2]])

    def test_distinct_eligible_pairs_and_equalities(self):
        x = torch.tensor([[0.],[0.],[1.],[2.]],dtype=torch.double)
        r = x.new_tensor([[0.],[0.],[1.],[1.]])
        delta = x.new_tensor([[0.],[0.],[0.],[1.]])
        flags = {'root':torch.tensor([1,0,1,0],dtype=torch.bool)}
        p = torch.tensor([[0,1],[0,2],[0,3]])
        row = risk.audit(x,r,delta,flags,p)
        # One identical pair excluded. Two exact-limit pairs already failed.
        self.assertEqual(row,dict(n=4,lost=3,affected=4,top_n=1,top_lost=3,root_n=2,
                                  root_lost=2,opposite_lost=1,eligible=3,opposite_eligible=1,
                                  root_eligible=2))

    def test_block_boundaries(self):
        x = torch.arange(515,dtype=torch.double)[:,None]
        delta = torch.zeros_like(x)
        delta[512] = 2.
        f = torch.arange(len(x))==512
        row = risk.audit(x,torch.zeros_like(x),delta,dict(switch=f),torch.tensor([[511,512],[512,514]]))
        self.assertEqual(row['eligible'],515*514//2)
        self.assertEqual(row['switch_eligible'],514)
        self.assertEqual(row['lost'],4)
        self.assertEqual(row['opposite_lost'],2)
        self.assertEqual(row['opposite_eligible'],2)

    def test_empty_opposite_pairs_and_no_losses(self):
        x = torch.zeros(1,2,dtype=torch.double)
        row = risk.audit(x,x,x,{},torch.empty(0,2,dtype=torch.long))
        self.assertEqual(row['eligible'],0)
        self.assertEqual(row['affected'],0)
        self.assertEqual(row['top_lost'],0)
        self.assertEqual(row['opposite_lost'],0)
        with self.assertRaises(ValueError):
            risk.audit(x,x,x+float('nan'),{},torch.empty(0,2,dtype=torch.long))
