"""Separate a successful reassignment from genuine overlap on a frozen pair."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from echo_case import decision,verify
    from report import rows


class TestEchoCase(unittest.TestCase):
    def test_remote_points_and_shared_third_chart(self):
        e = torch.tensor([[.05,.07,.23],[.08,.01,.19]],dtype=torch.double)
        s = torch.tensor([[1.,0.,.5],[0.,1.,.5]],dtype=torch.double)
        prior = torch.tensor([2,2])
        for gap,expected in [(.5,(0,1)),(.4,(1,0))]:
            s[:,2] = 1-gap
            items = list(decision(s,e,prior))
            wins = [r for r in items if r['top']]
            self.assertEqual([r['winner'] for r in wins],[0,1])
            for r in wins:
                self.assertEqual((r['shared'],r['isolated']),expected)
                self.assertTrue(r['accurate'] and r['rescued'] and r['changed'])
                self.assertFalse(r['winners_shared'] or r['both_ok'] or r['over'])
                self.assertAlmostEqual(sum(v['gate'] for v in items if v['side']==r['side']),1.)
        s[1,0] = s[0,1] = .75
        a = next(decision(s,e,prior))
        self.assertTrue(a['winners_shared'])
        self.assertFalse(a['both_ok'])

    def test_changed_hash_or_position_is_rejected(self):
        archive = rows(ATLAS/'results/basin_case.csv')
        prior = [dict(r,arm='prior',chart=int(r['chart']),side=int(r['side']),
                      **{k:float(r[k]) for k in ('distance','u','v','gap','error','code_gap','decoded_gap')})
                 for r in archive if r['arm']=='refined']
        verify(prior,archive)
        for update in [dict(point='other'),dict(distance=0.),dict(code_gap=2.)]:
            with self.assertRaises(ValueError):
                verify([dict(prior[0],**update),*prior[1:]],archive)
        with self.assertRaises(ValueError):
            verify(prior[:-1],archive)
