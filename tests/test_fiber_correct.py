"""Check secant direction, normalization and collision accounting."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from fiber_correct import MODES,penalty
    from fiber_mine import audit
    from fiber_report import check_bounds
    from fiber_filter import funnel
    from fiber_degree import build,degree
    from separator_rank import keys


class Collision(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([[[0.,.1],[0.,.2]],[[.3,0.],[.1,0.]]])
        self.energy = (self.x[:,1]-self.x[:,0]).square().sum(1).mean()

    def test_scale_and_sign(self):
        for arm in MODES:
            self.assertEqual(float(penalty(self.x,self.x,self.energy,arm)),0.)
        for arm in ('relative','absolute','half'):
            y = torch.zeros_like(self.x,requires_grad=True)
            value = penalty(y,self.x,self.energy,arm)
            torch.testing.assert_close(value,torch.tensor(1.))
            grad, = torch.autograd.grad(value,y)
            self.assertTrue(((grad[:,0]*(self.x[:,1]-self.x[:,0])).sum(1)>0).all())
            torch.testing.assert_close(grad[:,0],-grad[:,1])
            torch.testing.assert_close(penalty(self.x+.3,self.x,self.energy,arm),torch.tensor(0.))
        self.assertEqual(float(penalty(.6*self.x,self.x,self.energy,'half')),0.)
        self.assertGreater(float(penalty(.4*self.x,self.x,self.energy,'half')),0.)

    def test_strict_cutoff_and_repeated_crossing(self):
        ids = torch.tensor([0,1,4,5])
        bank = dict(k=torch.tensor([0]),pair=torch.tensor([[1,2]]))
        info = dict.fromkeys(('observed','latent','latent_random'),bank)
        code = keys(torch.tensor([0,0,1]),torch.tensor([[1,4],[4,1],[1,4]]),7)
        before = dict(code=code,gap=torch.tensor([.1,.1,.12]))
        after = dict(code=code,gap=torch.tensor([.11,.12,.01]))
        r = audit(after,before,info,ids,7)[3]
        self.assertEqual((r['roots'],r['unique'],r['before'],r['hit'],r['lost'],r['gained']),(2,1,1,1,1,1))

    def test_bad_witness_summary(self):
        r = dict(pool=2,roots=2,owned_roots=1,root_max_distance=.14)
        for group in ('root','owned'):
            for x,y in dict(bound_max=.06,error_max=.08,decoded_max=.02,bound_bad=1,error_bad=1).items():
                r[group+'_'+x] = y
        check_bounds(r)
        for k in ('root_error_bad','owned_bound_bad','root_decoded_max'):
            with self.assertRaises(ValueError):
                check_bounds(dict(r,**{k:0}))

    def test_unique_segments_and_rejected_filters(self):
        code = torch.tensor([5,4,4,9])
        dist = torch.tensor([.2,.04,.3,.02])
        data = funnel(code,dist,dict(near=code!=5,live=code!=9))
        self.assertEqual((data[0]['n'],data[0]['near'],data[0]['live']),(3,2,1))
        self.assertEqual((data[-1]['n'],data[-1]['near'],data[-1]['live']),(2,1,1))

    def test_signed_crossings_and_edge_contact(self):
        s = torch.linspace(-1.,1.,17,dtype=torch.double)
        a = torch.stack([s,0*s],1)[None]
        b = torch.stack([0*s,s],1)[None]
        w,ok = degree(a,b)
        self.assertTrue(bool(ok))
        self.assertEqual(abs(int(w)),1)
        self.assertEqual(int(degree(a,b.flip(1))[0]),-int(w))
        self.assertEqual(int(degree(a,b+2)[0]),0)
        self.assertFalse(bool(degree(a,b+torch.tensor([1.,0.]))[1]))

    def test_boxes_stop_at_track_endpoints(self):
        ids = torch.tensor([0,1,2,3,5,6,7,8,9])
        pair = torch.tensor([[1,6],[2,3],[3,7],[1,8],[5,7]])
        take,ix = build(ids,pair,1)
        self.assertEqual(take.tolist(),[0])
        self.assertEqual(ix.tolist(),[[[0,1,2],[5,6,7]]])


if __name__=='__main__':
    unittest.main()
