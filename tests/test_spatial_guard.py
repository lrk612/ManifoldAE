"""Check the step field against direct observation-space point and pair errors."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from spatial_guard import coefficients,solve


class SpatialGuardTests(unittest.TestCase):
    def check(self,x,r,d,B,w,bound,extra=None):
        result = solve(x,r,d,B,w,bound,extra)
        keys = {'constant','local'}
        if extra is not None:
            keys.add('protected')
        self.assertEqual(set(result),keys)
        # Recompute all admissible secants independently of the solver's coefficients.
        i,j = torch.triu_indices(len(x),len(x),1)
        gap = (x[i]-x[j]).norm(dim=1)
        pairs = (gap>0)&((r[i]-r[j]).norm(dim=1)<gap)
        points = r.norm(dim=1)<=bound
        initial = float(w@r.square().sum(1))
        losses = {}
        for mode,(beta,_) in result.items():
            with self.subTest(mode=mode):
                self.assertEqual(beta.dtype,torch.double)
                self.assertEqual(beta.shape,(B.size(1),))
                self.assertTrue(((beta>=0)&(beta<=1)).all())
                if mode=='constant':
                    torch.testing.assert_close(beta,beta[0].expand_as(beta))
                step = B@beta
                if mode=='protected':
                    self.assertTrue((step<=extra+1.e-10).all())
                y = r+step[:,None]*d
                losses[mode] = float(w@y.square().sum(1))
                self.assertTrue((y[points].norm(dim=1)<=bound).all())
                self.assertTrue(((y[i]-y[j]).norm(dim=1)[pairs]<gap[pairs]).all())
                self.assertLessEqual(losses[mode],initial+1.e-8)
        if {'local','constant'}<=losses.keys():
            self.assertLessEqual(losses['local'],losses['constant']+1.e-8)
        return {k:v[0] for k,v in result.items()}

    def test_pair_screen_across_blocks(self):
        rng = torch.Generator().manual_seed(13)
        x,r,d = torch.randn(3,269,2,generator=rng,dtype=torch.double)
        x[-1] = x[0]
        i,j = torch.triu_indices(len(x),len(x),1)
        gap = (x[i]-x[j]).norm(dim=1)
        valid = (gap>0)&((r[i]-r[j]).norm(dim=1)<gap)
        # Test both mixed corners independently, including pairs across row 256.
        maximum = torch.stack([(a[i]-b[j]).norm(dim=1)
                               for a in (r,r+d) for b in (r,r+d)]).amax(0)
        keep = valid&(maximum>=gap)
        a,b = coefficients(x,r,d)
        torch.testing.assert_close((a*len(x)+b).sort().values,i[keep]*len(x)+j[keep])

    def test_weighted_fit_and_interpolated_cap(self):
        x = torch.tensor([[0.],[3.],[6.]],dtype=torch.double)
        r = x.new_tensor([[-.2],[-.5],[-.8]])
        B = x.new_tensor([[1.,0.],[.5,.5],[0.,1.]])
        w = x.new_tensor([1.,2.,3.])
        beta = self.check(x,r,torch.ones_like(r),B,w,1.,x.new_tensor([1.,.4,1.]))
        # Weighted constant mean .6. The two local coefficients interpolate exactly.
        torch.testing.assert_close(beta['constant'],x.new_tensor([.6,.6]),rtol=0.,atol=1.e-5)
        torch.testing.assert_close(beta['local'],x.new_tensor([.2,.8]),rtol=0.,atol=1.e-5)
        # Only the midpoint is capped, hence beta_0 + beta_1 <= .8.
        torch.testing.assert_close(beta['protected'],x.new_tensor([.05,.75]),rtol=0.,atol=1.e-4)

    def test_interior_pair_can_fail_despite_safe_constant_steps(self):
        x = torch.tensor([[-2.],[0.],[.125],[2.]],dtype=torch.double)
        r = x.new_tensor([[.5],[.5],[.5],[0.]])
        d = x.new_full(x.shape,-.5)
        B = x.new_tensor([[1.,0.],[1.,0.],[0.,1.],[0.,1.]])
        w = x.new_tensor([1.,1.,1.,3.])
        # The unconstrained local optimum (1,.25) creates a .375 jump on
        # the .125 interior edge. Every constant step gives zero jump there.
        beta = self.check(x,r,d,B,w,1.)
        gap = float(beta['local'][0]-beta['local'][1])
        self.assertGreater(gap,.22)
        self.assertLess(gap,.25)

    def test_point_limit_with_safe_pairs(self):
        x = torch.tensor([[0.],[2.],[4.]],dtype=torch.double)
        r = x.new_tensor([[.25],[-.25],[-.25]])
        d = x.new_tensor([[1.],[.5],[.5]])
        w = x.new_tensor([1.,8.,8.])
        # The weighted optimum .35 overshoots the first point's radius.
        beta = self.check(x,r,d,torch.ones_like(x),w,.5)
        self.assertGreater(float(beta['constant'][0]),.22)
        self.assertLessEqual(float(beta['constant'][0]),.25)
        # Equality passes the point test. No outward step is now permitted.
        r[0] = .5
        beta = self.check(x,r,d,torch.ones_like(x),w,.5)
        for value in beta.values():
            torch.testing.assert_close(value,x.new_zeros(1))

    def test_old_failed_pairs_and_duplicates_do_not_block_descent(self):
        for gap in (0.,.125,.25):
            with self.subTest(gap=gap):
                x = torch.tensor([[0.],[gap],[3.]],dtype=torch.double)
                r = x.new_tensor([[.25],[.5],[0.]])
                d = x.new_tensor([[-.25],[0.],[0.]])
                beta = self.check(x,r,d,torch.ones_like(x),x.new_ones(3),1.)
                # This improves the first point while widening an already failed pair.
                self.assertGreater(float(beta['constant'][0]),.99)

    def test_no_descent_or_no_permitted_step(self):
        x = torch.tensor([[0.],[2.],[4.]],dtype=torch.double)
        r = x.new_tensor([[.1],[-.3],[.2]])
        B = x.new_tensor([[1.,0.],[.5,.5],[0.,1.]])
        for d,expected in ((r,0.),(-r,1.)):
            beta = self.check(x,r,d,B,x.new_ones(3),1.,x.new_zeros(3))
            torch.testing.assert_close(beta['protected'],x.new_zeros(2))
            torch.testing.assert_close(beta['local'],x.new_full((2,),expected))

    def test_one_zero_cap_leaves_other_coefficient_free(self):
        x = torch.tensor([[0.],[3.],[6.]],dtype=torch.double)
        r = x.new_tensor([[.5],[-.5],[-.5]])
        B = x.new_tensor([[1.,0.],[.5,.5],[0.,1.]])
        beta = self.check(x,r,-r,B,x.new_ones(3),1.,x.new_tensor([0.,1.,1.]))
        torch.testing.assert_close(beta['protected'],x.new_tensor([0.,1.]),rtol=0.,atol=1.e-5)

    def test_random_fields_preserve_all_original_passes(self):
        rng = torch.Generator().manual_seed(42)
        for dim in (1,2,5):
            with self.subTest(dim=dim):
                x = torch.randn(23,dim,dtype=torch.double,generator=rng)
                r = .32*torch.randn(x.shape,dtype=x.dtype,generator=rng)
                d = .7*torch.randn(x.shape,dtype=x.dtype,generator=rng)-r
                B = (-torch.cdist(x,x[:5]).square()).softmax(1)
                w,cap = torch.rand(2,len(x),dtype=x.dtype,generator=rng)
                self.check(x,r,d,B,w+.1,.5,cap)


if __name__=='__main__':
    unittest.main()
