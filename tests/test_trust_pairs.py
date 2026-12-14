"""Pointwise oracle for secant repair, deterioration and ordering."""
from itertools import combinations
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from trust_pairs import scan


def oracle(x,models,tag,limit):
    stats = dict(pairs=0,before=0,after=0,lost=0,rescued=0)
    candidates = []
    for i,j in combinations(range(len(x)),2):
        def length(v):
            return float((v[i]-v[j]).norm())
        dx = length(x)
        if dx<=1.e-12:
            continue
        old = length(models['base'])>=dx
        new = length(models[tag])>=dx
        stats['pairs'] += 1
        stats['before'] += old
        stats['after'] += new
        stats['lost'] += new and not old
        stats['rescued'] += old and not new
        if new and not old:
            candidates.append((-length(models[tag])/dx,i,j))
    return stats,[[i,j] for _,i,j in sorted(candidates)[:limit]]


class TrustPairTests(unittest.TestCase):
    def test_against_unordered_pairs_at_multiple_block_sizes(self):
        rng = torch.Generator().manual_seed(148)
        x,base,other = torch.randn(3,39,12,dtype=torch.double,generator=rng)[:,:,::2].unbind()
        x[16] = x[8]
        models = dict(update=other,base=base,perfect=torch.zeros_like(x))
        expected = {tag:oracle(x,models,tag,11) for tag in models}
        self.assertGreater(expected['update'][0]['lost'],11)
        self.assertGreater(expected['update'][0]['rescued'],0)
        for b in (1,6,20,384):
            result = scan(x,models,limit=11,block=b)
            self.assertEqual(list(result),list(models))
            for tag,(stats,pairs) in result.items():
                self.assertEqual((stats,pairs.tolist()),expected[tag])
                self.assertEqual((pairs.dtype,pairs.device),(torch.long,x.device))
                self.assertTrue(all(type(v)==int for v in stats.values()))

    def test_exclusion_cutoff_and_failure_equality(self):
        x = torch.tensor([[0.],[1.e-12],[3.e-12],[0.]],dtype=torch.double)
        records = dict(base=torch.zeros_like(x),equal=x)
        stats,pairs = scan(x,records,block=2)['equal']
        self.assertEqual(stats,dict(pairs=3,before=0,after=3,lost=3,rescued=0))
        self.assertEqual(pairs.tolist(),[[0,2],[1,2],[2,3]])
        stats,empty = scan(x,dict(base=x,repair=x*.999),limit=0)['repair']
        self.assertEqual(stats,dict(pairs=3,before=3,after=0,lost=0,rescued=3))
        self.assertEqual(empty.shape,(0,2))

    def test_top_limit_ties_and_large_common_translation(self):
        x = torch.arange(43,dtype=torch.double)[:,None]+1.e10
        models = dict(base=x*.5,large=2.*x)
        for b in (3,30):
            stats,pairs = scan(x,models,limit=44,block=b)['large']
            self.assertEqual(stats['lost'],903)
            self.assertEqual(pairs.tolist(),[[0,j] for j in range(1,43)]+[[1,2],[1,3]])
            self.assertEqual(scan(x,models,limit=0,block=b)['large'][0],stats)

    def test_no_pairs_and_invalid_inputs(self):
        x = torch.ones(4,3,dtype=torch.double)
        for n in (0,1,4):
            for stats,pairs in scan(x[:n],dict(base=x[:n],same=x[:n])).values():
                self.assertEqual(sum(stats.values()),0)
                self.assertEqual(pairs.shape,(0,2))
        for models in ({},dict(base=x[:-1]),dict(base=x.float()),dict(base=x,other=x*torch.inf)):
            with self.assertRaises(ValueError):
                scan(x,models)
        for kwargs in (dict(block=0),dict(limit=-1),dict(limit=.5)):
            with self.assertRaises(ValueError):
                scan(x,dict(base=x),**kwargs)


if __name__=='__main__':
    unittest.main()
