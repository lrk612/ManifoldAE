"""Match the direct SciPy switch audit on a pair of short physical trajectories."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.integrate import solve_ivp
import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import slope_dense as dense
    import span_flow as flow


class Short(flow.Tracks):
    def __init__(self):
        self.paths = [solve_ivp(flow.rhs,(20.,20.01),a,method='DOP853',dense_output=True,
                                max_step=.002,rtol=1.e-10,atol=1.e-12)
                      for a in ((1.,2.,20.),(1.,2.5,23.))]
        self.mean = np.array([1.,0.,0.])
        self.sd = np.array([.1,1.,1.])
        self.projection = torch.eye(3,dtype=torch.double)
        self.original = self.grid(1).float().double()

    def grid(self,n):
        p = np.stack([v.sol(np.linspace(20.,20.01,n+1)).T for v in self.paths])
        return torch.from_numpy((p-self.mean)/self.sd)


class Base(nn.Module):
    def encode(self,x,t):
        return x/.99

    def decode(self,h):
        return h


class Gate(nn.Module):
    def forward(self,h):
        t = h[:,0]
        return torch.stack((.5-t,t-.5,t*0+.12),1)


class Expert(nn.Module):
    def __init__(self,factor):
        super().__init__()
        self.factor = nn.Parameter(torch.tensor(factor,dtype=torch.double))

    def forward(self,h):
        return h*self.factor,h


class TestSlopeDense(unittest.TestCase):
    def test_interpolation(self):
        tracks = Short()
        f = torch.linspace(0.,1.,101,dtype=torch.double)
        path = torch.arange(len(f))%2
        packed = dense.Dense(tracks,'cpu')
        torch.testing.assert_close(packed.at(path,f),tracks.at(path,f),rtol=1.e-12,atol=1.e-12)

    def test_coarse_and_fine_keep_only_required_brackets(self):
        win = torch.zeros(1,17,dtype=torch.long)
        win[0,1] = 1
        win[0,2:] = 2
        win[0,7:] = 0
        items,levels,source = dense.brackets(win)
        old,_ = flow.brackets(win)
        self.assertLess(len(items),len(old))
        self.assertEqual(levels[1][1]['hidden'],3)
        self.assertEqual(items[levels[16][0],1].tolist(),[0,1,6])
        torch.testing.assert_close(old[source],items)

    def compare(self,device):
        tracks = Short()
        net = nn.Module()
        net.autoencoder = Base()
        net.moe = nn.Module()
        net.moe.gate = Gate()
        net.moe.experts = nn.ModuleList([Expert(k) for k in (1.,1.0015,.9998)])
        w = torch.eye(3,dtype=torch.double)
        scale = torch.tensor(1.,dtype=torch.double)
        x = tracks.original
        a,b,e = flow.read(net,[x.flatten(0,1)],w,1.)
        ref = dict(weight=flow.digest(w),observations=flow.digest(x))
        for s,prefix in [(a,'before_'),(b,'after_')]:
            row,_,_ = flow.inspect(s.view(2,2,3),e.view(2,2,3),torch.arange(3))
            ref.update({prefix+k:v for k,v in row.items()})
        direct,events = flow.audit(net,tracks,torch.arange(3),w,scale,1.,ref)
        ds = SimpleNamespace(high=x,projection_matrix=np.eye(3))
        with patch.object(flow,'Tracks',return_value=tracks) as solve,patch.object(dense,'_cache',{}):
            summary,rows = dense.evaluate(net,ds,w,scale,1.,451190,device)
            dense.cached(ds,451190)
            self.assertEqual(solve.call_count,1)
        self.assertTrue(net.training and all(p.requires_grad and not p.is_cuda for p in net.parameters()))
        before = [v for v in events if v['arm']=='metric']
        self.assertTrue(rows)
        for r in rows:
            old = before[r['span_id']]
            self.assertEqual(r['levels'],' '.join(k for k in old['levels'].split() if k in ('1','16')))
            for k in ('path','src','dst','third','lo16','hi16','frame','tie_side','tie_gap',
                      'velocity_gap','velocity_error'):
                self.assertAlmostEqual(r[k],old[k],places=8)
        self.assertEqual([v['grid'] for v in summary],[1,16])
        for r in summary:
            old, = [v for v in direct if v['grid']==r['grid'] and v['arm']=='metric']
            for k,v in r.items():
                if k.endswith('_id'):
                    self.assertEqual(rows[v]['span_id'],old[k])
                elif isinstance(v,str):
                    self.assertEqual(v,old[k])
                else:
                    self.assertAlmostEqual(v,old[k],places=8)

    def test_cpu(self):
        self.compare('cpu')

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda(self):
        self.compare('cuda')
