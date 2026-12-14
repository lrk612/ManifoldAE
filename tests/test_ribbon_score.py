"""Compare gate-only batch scoring with the original per-model reference."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import held_pairs
    import joint_eval
    from ribbon_score import failures,scores


class Autoencoder(nn.Module):
    def encode(self,x,t):
        return x/t

    def decode(self,f):
        return f


class Expert(nn.Module):
    def __init__(self,factor):
        super().__init__()
        self.encoder = nn.Identity()
        self.decoder = nn.Linear(2,2,bias=False)
        with torch.no_grad():
            self.decoder.weight.copy_(factor*torch.eye(2))

    def forward(self,h):
        z = self.encoder(h)
        return self.decoder(z),z


class Model(nn.Module):
    def __init__(self,offset):
        super().__init__()
        self.autoencoder = Autoencoder()
        self.moe = nn.Module()
        self.moe.experts = nn.ModuleList([Expert(0.),Expert(3.)])
        self.moe.gate = lambda h:torch.stack([h[:,0]+offset,-h[:,0]],1)

    def forward(self,x,t,hard=False):
        h = self.autoencoder.encode(x,t)
        p = self.moe.gate(h).softmax(1)
        if hard:
            p = nn.functional.one_hot(p.argmax(1),p.size(1)).to(p)
        y = torch.stack([e(h)[0] for e in self.moe.experts],1)
        return (y*p[...,None]).sum(1),p[...,None]


class ScoreTests(unittest.TestCase):
    def test_exact_threshold_and_empty_charts(self):
        x = torch.tensor([[0.],[1.e-12],[1.],[1.]],dtype=torch.double)
        r = torch.stack([x,x*1.5,x*.5],1)
        use = torch.ones(3,4,3,dtype=torch.bool)
        use[1,:,1] = False
        use[2,:,:2] = False
        # Two of six pairs are excluded, including a pair exactly at the distance cutoff.
        for block in (1,2,256):
            self.assertEqual(failures(x,r,use,block).tolist(),[8,4,0])

    def test_unions_share_only_distances(self):
        gen = torch.Generator().manual_seed(419)
        x = torch.randn(37,4,dtype=torch.double,generator=gen)
        x[-1] = x[0]
        r = torch.randn(37,3,4,dtype=x.dtype,generator=gen)
        use = torch.rand(5,37,3,generator=gen)<.65
        use[:,:,2] = False
        use[0,:,1] = False
        expected = []
        for mask in use:
            count = 0
            for k,ids in enumerate(mask.T):
                q = x[ids]
                count += held_pairs.pair_stats(q,r[ids,k],q,0,block=5)['test_bad']
            expected.append(count)
        with patch.object(torch,'cdist',wraps=torch.cdist) as distances:
            self.assertEqual(failures(x,r,use,block=40).tolist(),expected)
            # Two nonempty charts, two distances each, independent of model count.
            self.assertEqual(distances.call_count,4)
        self.assertEqual(failures(x,r,use,block=5).tolist(),expected)

    def test_reference_scores_and_no_inter_run_switch(self):
        path = torch.tensor([[[-1.,0.],[-.25,.1],[-.125,.2]],
                             [[.125,.1],[.25,.2],[1.,.4]]],dtype=torch.double)
        x = torch.tensor([[-1.,-1.],[-.5,0.],[.75,1.],[1.,0.]],dtype=path.dtype)
        bank = dict(shift=Model(.5).double(),normal=Model(0.).double())
        result = scores(bank,path,x,2.5,.7)
        # The reference acceptance audit is unrelated to these gate-only scores.
        with patch.object(joint_eval,'audit',return_value=[dict(accepted=1)]*2):
            original = joint_eval.evaluate('ks',bank,path,2.5,x,2)
        for row,ref in zip(result,original):
            for key in ('tag','K','d','n','hard','soft','switches'):
                self.assertEqual(row[key],ref[key])
            checks = list(held_pairs.check(bank[row['tag']],x,path.flatten(0,1)))
            self.assertEqual(row['secants'],sum(r['test_bad'] for r in checks))
            self.assertEqual(row['support'],sum(r['test_support'] for r in checks))
            self.assertEqual(row['overlap'],row['support']-6)
            self.assertLess(max(row['soft_check'],row['noisy_check']),1.e-6)
        shifted,base = result
        self.assertEqual((base['switches'],shifted['switches']),(0,1))
        self.assertEqual((base['lost_overlap'],base['gained_overlap']),(0,0))
        self.assertEqual((shifted['lost_overlap'],shifted['gained_overlap']),(1,1))
        self.assertEqual(base['support'],8)
