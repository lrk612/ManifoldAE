"""Small independent checks for the time calibration and overlap sampling design."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from core.model import MoE_BottleneckNet
    from ramp_band import GateMatch
    from ramp_path import grid_risk
    from ramp_report import unpack


class Paired(unittest.TestCase):
    def test_v_target_matches_per_expert_formula(self):
        torch.manual_seed(12931)
        x = torch.randn(13,4,dtype=torch.double)
        noise = torch.randn_like(x)
        t = .72
        p = torch.randn(3,13,2,dtype=torch.double).softmax(-1)
        y = torch.randn(3,13,2,4,dtype=torch.double)
        result = grid_risk(p,y,x,t)
        xt = t*x+(1-t)*noise
        for g in range(3):
            for d in range(3):
                error = (y[d]-xt[:,None])/(1-t)-(x-noise)[:,None]
                risk = (p[g]*error.square().mean(2)).sum(1).mean()
                app = (p[g][:,:,None]*error).sum(1).square().mean()
                torch.testing.assert_close(result[g,d],torch.stack([risk,app]))

    def test_independent_score_stream(self):
        torch.manual_seed(997)
        net = MoE_BottleneckNet(5,n_experts=3)
        x = torch.randn(28,5)
        pair = torch.tensor([[0,1],[2,0],[2,1]])
        cfg = SimpleNamespace(steps=10,batch=16,seed=1)
        state = torch.random.get_rng_state()
        with patch('builtins.print'):
            buffer = GateMatch(net,x,x[:3],pair,'tie',cfg)
        self.assertEqual(len(buffer.h),6)
        self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
        self.assertEqual(buffer.keys.tolist(),[[0,1],[1,0],[2,0],[0,2],[2,1],[1,2]])

    def test_incomplete_or_misaligned_time_grid(self):
        data = [dict(step=str(n),t=str(t),gate=str(i),inverse=str(j),
                     fit='1',soft='0',probe='1',probe_soft='0')
                for n,t in enumerate(np.linspace(.01,.99,100)[-6:])
                for i in range(5) for j in range(5)]
        self.assertEqual(unpack(data[::-1])[1].shape,(6,5,5,4))
        for broken in (data[:-1],data+[data[0]],[*data[:-1],dict(data[-1],t='0.90')],
                       [*data[:-1],dict(data[-1],soft='2')]):
            with self.assertRaises(ValueError):
                unpack(broken)
