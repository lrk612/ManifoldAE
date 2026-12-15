"""Fixed physical intervals, alternative experts and conservation across gates."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from basin_bridge import compare,edges,stratify
    from basin_report import check_intervals


def tracks(n,t,switches,failed):
    # Only the first interval of each named trajectory changes or fails.
    s = torch.zeros(n,t,2)
    s[:,:,0] = 1.
    s[switches,0,1] = 2.
    e = torch.zeros_like(s)
    e[failed,0] = .1
    return edges(s,e)


class TestBasinBridge(unittest.TestCase):
    def test_candidates_nonwinners_and_failure_only_counts(self):
        # In order: common alternative, alternative outside the band, only one
        # successful winner, failed unchanged owner, successful switch.
        s = torch.tensor([[[1,.8,.9,.5],[.8,1,.9,.9]],
                          [[1,0,.9,0],[0,1,.5,0]],
                          [[1,.8,.8,.8],[.8,1,.8,.8]],
                          [[0,0,1,0],[0,0,1,0]],
                          [[1,.8,.8,.8],[.8,1,.8,.8]]],dtype=torch.double)
        e = torch.tensor([[[0,.09,.05,.03],[.06,0,.03,.05]],
                          [[0,.08,.01,.08],[.07,0,.01,.08]],
                          [[0,.11,.08,.08],[.02,0,.08,.08]],
                          [[.2,.2,.2,.2],[.2,.2,.2,.2]],
                          [[.05]*4,[.05]*4]],dtype=torch.double)
        r = edges(s,e)
        self.assertEqual(r['switch'].shape,(5,1))
        for field,expected in dict(switch=[1,1,1,0,1],fail=[1,1,1,1,0],owner_bad=[0,0,0,1,0],
                                   inside=[1,0,1,1,1],cross_count=[2,1,1,0,4],common_count=[1,0,1,0,4],
                                   other=[1,1,0,0,1],available=[1,0,0,0,1]).items():
            self.assertEqual(r[field][:,0].tolist(),expected,field)
        self.assertEqual(stratify(r,r['switch']),dict(intervals=4,failed=3,owner_bad=0,inside=2,
            other=2,available=1,cross_none=0,cross_one=2,cross_two=1,common_none=1,common_one=2,
            common_two=0,path=2,index=0,src=0,dst=1,worst=.11))
        self.assertNotIn('path',stratify(r,torch.zeros_like(r['switch'])))

    def test_common_lost_new_and_unchanged_intervals(self):
        items = dict(first=tracks(4,2,[0,1],[0,1,3]),stress=tracks(4,2,[0,2],[2,3]))
        data = {(r['arm'],r['scope']):r for r in compare(items)}
        self.assertEqual(len(data),12)
        for scope,expected in dict(all=(4,3,2,2,1),union=(3,2,1,2,1),both=(1,1,0,1,0),
                                    left=(1,1,0,1,0),right=(1,0,1,0,1),neither=(1,1,1,0,0)).items():
            a,b = data['first',scope],data['stress',scope]
            for row in (a,b):
                actual = row['intervals'],a['failed'],b['failed'],row['rescued'],row['damaged']
                self.assertEqual(actual,expected,scope)
                self.assertEqual(a['failed']-b['failed'],row['rescued']-row['damaged'])

    def test_full_interval_ledger_and_rejection(self):
        cases = dict(first=([0,1],[0,1,3]),stress=([0,2],[2,3]),island=([0,1,2],[1]),refined=([],[1]))
        items = {a:tracks(10,2000,s,f) for a,(s,f) in cases.items()}
        expected = {a:dict(tracks='paired',switches=len(s),fail=len(set(s)&set(f)))
                    for a,(s,f) in cases.items()}
        data = [dict(r,tracks='paired') for r in compare(items)]
        self.assertEqual(len(data),72)
        self.assertEqual({r['intervals'] for r in data if r['scope']=='all'},{19990})
        check_intervals(data,expected)
        for change in (dict(rescued=0),dict(damaged=0),dict(cross_none=0),
                       dict(available=1),dict(tracks='different')):
            with self.subTest(change=change),self.assertRaises(ValueError):
                check_intervals([dict(data[0],**change),*data[1:]],expected)
        with self.assertRaises(ValueError):
            check_intervals(data[:-1],expected)
