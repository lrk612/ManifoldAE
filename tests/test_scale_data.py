"""Blocked residual fitting uses only complete training windows."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import chart_tracks
    import chord_check
    import scale_data


def observations(n):
    return torch.arange(n,dtype=torch.float32)[:,None].expand(-1,64)


class ScaleDataTests(unittest.TestCase):
    def test_lorenz_complete_runs_and_pool_order(self):
        cfg = SimpleNamespace(name='lorenz')
        tracks = observations(32000).reshape(16,2000,64).clone()
        take = np.random.default_rng(1).choice(32000,5000,replace=False)
        x = tracks.flatten(0,1)[take]
        with patch.object(chart_tracks,'generate_training_data',return_value={'train':tracks}):
            full,folds = scale_data.training(cfg,x)
            torch.testing.assert_close(full,chart_tracks.training(cfg,x))
            self.assertEqual([len(v[0]) for v in folds],[2508,2492])
            for i,(subset,(points,ids,edges),held) in enumerate(folds):
                torch.testing.assert_close(subset,x[take//16000==i])
                torch.testing.assert_close(points[ids],subset)
                torch.testing.assert_close(held,[tracks.chunk(2)[1-i]])
                self.assertEqual(len(edges),8*1999)
                self.assertTrue((points[edges[:,1],0]-points[edges[:,0],0]==1).all())
            with self.assertRaisesRegex(ValueError,'batch'):
                scale_data.training(cfg,x[:-1])
            # Test overlap in the full archive even outside the sampled pool.
            unseen = np.setdiff1d(np.arange(16000,32000),take)[0]
            tracks.flatten(0,1)[unseen] = tracks[0,0]
            with self.assertRaisesRegex(ValueError,'overlap'):
                scale_data.training(cfg,x)

    def test_ks_midpoint_gap_and_extra_windows(self):
        cfg = SimpleNamespace(name='ks',source=Path('unused'),device='cpu')
        main = observations(3939)[None]
        runs = observations(2179*21).reshape(-1,21,64)+10000
        mat = dict(udata=runs.flatten(0,1).numpy().T,t=np.tile(np.arange(21)*.05,len(runs)))
        spans = dict(train=(0,3939),val=(3939,5252),test=(5252,6565))
        meta = dict(train=main,dt=.05,split_ranges=spans)
        rng = torch.Generator().manual_seed(1)
        take = torch.randperm(1303,generator=rng)[:157]
        extra = runs[take,torch.randint(21,(157,),generator=rng)]
        x = (torch.cat((main[0],extra))-3)/2
        with patch.object(chart_tracks.pde,'load_data',return_value=meta), \
                patch.object(chart_tracks,'checkpoint',return_value=dict(center=3.,scale=2.)), \
                patch.object(chord_check,'loadmat',return_value=mat):
            full,folds = scale_data.training(cfg,x)
            torch.testing.assert_close(full,chart_tracks.training(cfg,x))
            torch.testing.assert_close(scale_data.extra_ks(cfg),(runs[1741:1751]-3)/2)
        self.assertEqual([len(v[0]) for v in folds],[2051,2042])
        for i,(subset,(points,ids,edges),held) in enumerate(folds):
            a,b = ((0,1969),(1969,3939))[i]
            keep = (3*take>=a)&(3*take+30<b)
            torch.testing.assert_close(subset,(torch.cat((main[0,a:b],extra[keep]))-3)/2)
            torch.testing.assert_close(points[ids],subset)
            self.assertEqual(len(edges),b-a-1+(647-i)*20)
            other = (main[:,1969:],runs[657:1303]) if i==0 else (main[:,:1969],runs[:647])
            torch.testing.assert_close(held,[(v-3)/2 for v in other])
