"""Training-only archives, local secants and directional constraints."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import chart_cross
    import chart_guard
    import chart_span
    import chart_tracks
    import chord_check
    from core.model import MoE_AE
    from patch_model import Model


class Clean(nn.Module):
    def encode(self,x,t):
        return x/t

    def decode(self,f):
        return 1.001*f


def example(n=8):
    with torch.random.fork_rng(devices=[]):
        moe = MoE_AE(2,2,2).double()
    moe.gate = nn.Identity()
    for e in moe.experts:
        e.encoder,e.decoder = nn.Identity(),nn.Identity()
    t = torch.arange(1,n+1,dtype=torch.double)
    t = torch.cat((-t.flip(0),t))
    return Model(Clean(),moe),torch.stack((t,.1*t.cos()),1)


class ChartTracksTests(unittest.TestCase):
    def test_lorenz_deduplicates_without_joining_runs(self):
        train = torch.tensor([[[5.],[3.],[9.]],[[5.],[7.],[4.]]])
        x = torch.tensor([[9.],[5.],[7.],[5.]])
        data = dict(train=train,test=train+100)
        cfg = SimpleNamespace(name='lorenz')
        with patch.object(chart_tracks,'generate_training_data',return_value=data):
            obs,old,edges = chart_tracks.training(cfg,x)
            with self.assertRaises(ValueError):
                chart_tracks.training(cfg,x+100)
        self.assertEqual(len(obs),5)
        torch.testing.assert_close(obs[old],x)
        self.assertEqual(obs[edges,0].tolist(),[[5.,3.],[3.,9.],[5.,7.],[7.,4.]])
        with self.assertRaises(ValueError):
            chart_tracks.variants(None,x.flip(0),(obs,old,edges))

    def test_ks_uses_only_complete_training_bursts(self):
        # Starts 0 and 3 fit. The run at 6 ends at 26, already validation.
        cfg = SimpleNamespace(name='ks',source=Path('unused'))
        main = torch.arange(26.).reshape(1,26,1)
        dt = .075
        meta = dict(train=main,test=main+999,dt=dt,split_ranges={'train':(0,26),'test':(26,52)})
        mat = dict(udata=np.arange(100.,184.)[None,:],t=np.tile(np.arange(21)*dt,4))
        stats = dict(center=3.,scale=2.)
        x = torch.tensor([[0.],[25.],[120.],[141.]])
        with patch.object(chart_tracks.pde,'load_data',return_value=meta), \
                patch.object(chart_tracks,'checkpoint',return_value=stats), \
                patch.object(chord_check,'loadmat',return_value=mat):
            obs,old,edges = chart_tracks.training(cfg,(x-3)/2)
        torch.testing.assert_close(obs[old],(x-3)/2)
        self.assertEqual(len(obs),26+42)
        expected = [[j,j+1] for a,n in [(0,26),(100,21),(121,21)] for j in range(a,a+n-1)]
        self.assertEqual((obs[edges,0]*2+3).tolist(),expected)

    def test_switch_ends_and_local_edge_indices(self):
        net,x = example()
        data = chart_tracks.archive(x,[x.unsqueeze(0)])
        with patch.object(chart_tracks,'system',wraps=chart_guard.system) as fit, \
                patch.object(chart_tracks,'boost',wraps=chart_tracks.boost) as boost:
            _,log = chart_tracks.variants(net,x,data)
        self.assertTrue(all(r['switches']==1 for r in log))
        for k in range(2):
            dense,edges,slopes = [q.args[2] for q in fit.call_args_list[3*k:3*k+3]]
            u,pairs = boost.call_args_list[k].args[4:6]
            # The adjacent expert must also fit the opposite switch endpoint.
            torch.testing.assert_close(dense,((u[:,0]>0)==(k==0)).double())
            torch.testing.assert_close(edges,dense+4.*(u[:,0].abs()==1))
            torch.testing.assert_close(slopes,edges)
            torch.testing.assert_close(u[pairs[:,0]],u[:-1])
            torch.testing.assert_close(u[pairs[:,1]],u[1:])
            self.assertEqual(len(u),9)

    def test_boost_uses_normalized_chords_and_clips_only_large_slopes(self):
        x = torch.tensor([[0.],[2.],[3.],[3.]],dtype=torch.double)
        A = torch.eye(4,dtype=x.dtype)
        H = x.new_tensor([[2.,4.],[0.,0.],[.25,0.],[20.,0.]])
        err = x.new_tensor([[4.,4.],[0.,0.],[0.,0.],[0.,0.]])
        pairs = torch.tensor([[0,1],[1,2],[2,3]])
        def fit(links,n):
            return chart_tracks.boost(A,H,A,err,x,links,2.,rounds=n)
        for batch,n in [(pairs,0),(pairs[-1:],2),(pairs[:0],2)]:
            torch.testing.assert_close(fit(batch,n),(A,H))
        with self.assertRaises(ValueError):
            fit(pairs,-1)
        # Initial slopes are (3,4) and (-.25,0). Ignore the duplicate observation.
        C = torch.stack(((A[0]-A[1])/2,A[1]-A[2]))
        target = x.new_tensor([[.48-2,.64-2],[-.25,0.]])
        beta = .12**2*4/2
        expected = A+beta*C.T@C,H+beta*C.T@target
        torch.testing.assert_close(fit(pairs,1),expected)
        torch.testing.assert_close(fit(pairs.flip(1),1),expected)

    def test_unordered_neighbor_chords(self):
        x = torch.tensor([[0.],[1.],[1.],[3.]],dtype=torch.double)
        A = torch.eye(len(x),dtype=x.dtype)
        r = x.new_tensor([[0.],[.9],[.9],[6.]])
        self.assertEqual(chart_cross.chords(x[:1],A[:1],r[:1],2.),[])
        (a,v,w), = chart_cross.chords(x,A,r,2.)
        # All distinct-index pairs except the two coincident samples.
        i,j = torch.tensor([[0,1],[0,2],[0,3],[1,3],[2,3]]).T
        d = x[j]-x[i]
        torch.testing.assert_close(a,(A[i]-A[j])/d)
        torch.testing.assert_close(v,(r[i]-r[j])/d)
        raw = x.new_tensor([1.1,1.1,4.1,4.1,4.1])
        torch.testing.assert_close(w,raw/raw.sum()*.12**2*4)

    def test_extra_points_do_not_change_the_original_basis(self):
        net,x = example()
        base,_ = chart_cross.variants(net,x,x[:0])
        models,log = chart_cross.variants(net,x,5*x)
        self.assertEqual([r['expanded'] for r in log],[8,16,16]*2)
        for k,e in enumerate(base['coarse'].moe.experts):
            ref = e.decoder.correction
            for tag in ('coarse','more','chord'):
                layer = models[tag].moe.experts[k].decoder.correction
                for name in ('origin','precondition','c','r'):
                    torch.testing.assert_close(getattr(layer,name),getattr(ref,name))
                if tag=='coarse':
                    torch.testing.assert_close(layer.coef,ref.coef)

    def test_span_jvps_match_analytic_derivatives(self):
        x = torch.tensor([[.2,1.],[.4,.7],[-.5,.3]],dtype=torch.double)
        span = x.new_tensor([[.6,.8],[-.8,.6]])
        weights = x.new_tensor([1.,.15,0.])
        def fn(u):
            return u.sin(),u.square()-u
        G,H = chart_guard.span_rows(fn,x,span,weights,3.,2)
        w = (weights*9/2).sqrt()[:,None]
        J = torch.cat([w*x.cos()*v for v in span])
        D = torch.cat([w*(2*x-1)*v for v in span])
        torch.testing.assert_close(G,J.T@J)
        torch.testing.assert_close(H,-J.T@D)

    def test_span_and_drift_have_different_derivative_targets(self):
        net,x = example(20)
        with patch.object(chart_guard,'guard',wraps=chart_guard.guard) as solve, \
                patch.object(chart_guard,'system',wraps=chart_guard.system) as fit:
            models,_ = chart_span.variants(net,x)
        self.assertEqual(set(models),{'base','drift','span','weak'})
        for k in range(2):
            G,H = chart_guard.system(*fit.call_args_list[3*k].args)
            drift,full,weak = [q.args[3:5] for q in solve.call_args_list[3*k:3*k+3]]
            torch.testing.assert_close(drift[0],full[0])
            torch.testing.assert_close(drift[1],H)
            self.assertGreater(float((full[1]-H).norm()),1.e-8)
            for j,base in enumerate((G,H)):
                torch.testing.assert_close(weak[j]-base,(full[j]-base)/16)
