"""Check time neighborhoods, narrow routing kernels and trajectory cache identities."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from arc_search import pack
    from jet_paths import stencil
    from segment_mine import check,digest
    from segment_route import DirectOffer,adjacent,arcs,radial


class SegmentRouteTests(unittest.TestCase):
    def test_adjacent_repeats_unavailable_neighbors(self):
        ids = torch.tensor([0,1,2,4,6,7])
        pair = torch.tensor([[0,2],[1,3],[4,5]])
        left,right = adjacent(ids,pair)
        self.assertEqual(left.tolist(),[[0,1],[0,3],[4,4]])
        self.assertEqual(right.tolist(),[[1,2],[2,3],[5,5]])
        for idx,edges in [(ids.flip(0),pair),(ids.float(),pair),(ids,pair+1),(ids,pair-1)]:
            with self.assertRaises(ValueError):
                adjacent(idx,edges)

    def test_root_and_midpoint_columns_follow_the_central_edge(self):
        # Two independent parabolas with a discontinuity between their runs.
        u = torch.arange(4,dtype=torch.double)
        x = torch.stack([u.square(),100.+u.square()])[:,:,None]
        points,ids,_ = pack([x])
        coeff = stencil(points,ids,5)
        pair = torch.tensor([[2,3],[1,4]])
        t = u.new_tensor([[.125,.625],[.75,.25]])
        one = arcs(coeff,ids,pair,t,1)
        wide = arcs(coeff,ids,pair,t,3)
        self.assertEqual(wide.shape,(4,16,1))
        torch.testing.assert_close(wide[:,:6],one)
        offset = u.new_tensor([0.,100.,0.,100.])
        begin = u.new_tensor([2.,0.,1.,1.])
        torch.testing.assert_close(wide[:,0,0],offset+(begin+t.flatten()).square())
        torch.testing.assert_close(wide[:,3,0],offset+(begin+.5).square())
        grid = torch.arange(5,dtype=torch.double)/4
        for start,edges in [(1,begin),(6,(begin-1).clamp_min(0)),(11,(begin+1).clamp_max(2))]:
            values = offset[:,None]+(edges[:,None]+grid).square()
            torch.testing.assert_close(wide[:,start:start+5,0],values)
        with self.assertRaises(ValueError):
            arcs(coeff,ids,pair,t,2)

    def test_radial_preserves_small_displacements_far_from_the_first_center(self):
        for dtype,w in ((torch.float32,2.**-9),(torch.float64,2.**-27)):
            centers = torch.tensor([[0.,0.],[16384.,-16384.]],dtype=dtype)
            widths = centers.new_tensor([1.,w])
            shift = centers.new_tensor([[0.,0.],[1.,0.],[1.,-2.]])
            x = centers[1]+shift*w
            dx = centers.new_tensor([2.,-3.]).expand_as(x)*w
            expected = torch.exp(-.5*shift.square().sum(1))
            out,deriv = torch.func.jvp(lambda a:radial(a,centers,widths),(x,),(dx,))
            torch.testing.assert_close(radial(x,centers,widths),out)
            torch.testing.assert_close(out[:,1],expected)
            torch.testing.assert_close(deriv[:,1],-expected*(shift*(dx/w)).sum(1))
            self.assertTrue((out[:,0]==0.).all())

    def test_direct_offer_jvp_includes_time_and_state_for_multiple_blocks(self):
        v = torch.linspace(-1.,1.,257,dtype=torch.double)[:,None]
        h = torch.cat([v,-v,v+.25,.7+.1*v],1)
        dh = torch.cat([v+1.,v,.25-v,v+.5],1)
        raw = lambda a:a[:,:2]
        c,w,coef = h.new_tensor([[.25]]),h.new_tensor([.4]),h.new_tensor([[.75,-.5]])
        gate = DirectOffer(raw,c,w,coef)
        y,dy = torch.func.jvp(gate,(h,),(dh,))
        t = h[:,3:]
        denominator = w.square()+((1.-t)/t).square()
        a = (w.square()+(.01/.99)**2)/denominator
        da = a*2.*(1.-t)/t.pow(3)/denominator*dh[:,3:]
        f = torch.exp(-.5*(v/w).square())*coef
        df = -f*v/w.square()*dh[:,2:3]
        expected = raw(h)+4.*a*f.tanh()
        slope = raw(dh)+4.*(da*f.tanh()+a*(1.-f.tanh().square())*df)
        torch.testing.assert_close(gate(h),expected)
        torch.testing.assert_close(y,expected)
        torch.testing.assert_close(dy,slope)

    def test_observation_channels_budget_and_empty_gate(self):
        h = torch.tensor([[1.,2.,3.,.5,.99],[1.,2.,3.,.5,.1]],dtype=torch.double)
        c,w,coef = h.new_tensor([[.5]]),h.new_tensor([.01]),h.new_tensor([[-100.,100.]])
        raw = lambda a:a[:,:2]
        change = DirectOffer(raw,c,w,coef)(h)-raw(h)
        torch.testing.assert_close(change[0],h.new_tensor([-4.,4.]))
        self.assertTrue((change[1].abs()<change[0].abs()).all())
        torch.testing.assert_close(DirectOffer(raw,c[:0],w[:0],coef[:0])(h),raw(h))

    def test_cache_excludes_resegmentation_even_with_identical_points_and_counts(self):
        net = nn.Linear(1,1).double()
        net.moe = nn.Module()
        net.moe.experts = nn.ModuleList([nn.Identity(),nn.Identity()])
        x = torch.arange(8,dtype=torch.double).view(1,8,1)
        old = pack([x[:,:4],x[:,4:]])
        other = pack([x[:,:3],x[:,3:]])
        sig,edges = digest(net,old)
        self.assertEqual(digest(net,other)[0],sig)
        self.assertEqual(other[1].shape,edges.shape)
        state = dict(split='train',digest=sig,edges=edges,cache=[(),()])
        check(state,net,pack([x.reshape(2,4,1)]),'train')
        for data,path,split in [(state,other,'train'),(state,old,'test'),
                                (state,pack([(x+.25).reshape(2,4,1)]),'train'),
                                (dict(state,cache=[()]),old,'train')]:
            with self.assertRaises(ValueError):
                check(data,net,path,split)
        with torch.no_grad():
            net.weight.add_(1.)
        with self.assertRaises(ValueError):
            check(state,net,old,'train')


if __name__=='__main__':
    unittest.main()
