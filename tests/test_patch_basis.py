"""Independent checks of radial patch weights and the shared linear readout."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from patch_basis import Response, chain_jets, local_jets, regress


class PatchBasisTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(31)
        def draw(n,d):
            return torch.randn(n,d,generator=rng,dtype=torch.double)
        # On nonuniform edges the acceleration need not be normal to the edge.
        self.jets = chain_jets(draw(8,3)*.3,draw(8,4))
        self.x = draw(5,3)*.4
        self.sigma = torch.linspace(.12,.5,5,dtype=torch.double)[:,None]
        self.step = .35

    def test_explicit_quadratic_distance_and_point_control(self):
        c,v,b,off,h,slope = self.jets
        dx = self.x[:,None]-c
        var = self.sigma.square()+.25*self.step**4
        s = (dx*v).sum(-1,keepdim=True)
        curve = c+s*v+.5*(s.square()-off)*b
        distance = (self.x[:,None]-curve).square().sum(-1)
        penalty = s.squeeze(-1).square()/(self.sigma.square()+self.step**2)
        w = (-.5*(distance/var+penalty)).softmax(1)
        expected = (w[...,None]*(h+s*slope)).sum(1)
        actual = Response(self.jets,self.step,'patch')(self.x,self.sigma)
        torch.testing.assert_close(actual,expected)
        point = Response(self.jets,self.step,'point')(self.x,self.sigma)
        torch.testing.assert_close(point,(-.5*dx.square().sum(-1)/var).softmax(1)@h)

    def test_rotation_translation_and_local_orientation(self):
        c,v,b,off,h,slope = self.jets
        q = torch.linalg.qr(self.x[:3]).Q
        shift = self.x[3]
        sign = c.new_tensor([1,-1,1,-1,-1,1,1])[:,None]
        jets = (c@q+shift,(v@q)*sign,b@q,off,h,slope*sign)
        original = Response(self.jets,self.step,'patch')
        moved = Response(jets,self.step,'patch')
        torch.testing.assert_close(moved(self.x@q+shift,self.sigma),original(self.x,self.sigma))

    def test_jvp_in_location_and_noise(self):
        model = Response(self.jets,self.step,'patch')
        x,t = self.x,self.sigma
        dx,dt = x.flip(0),t.flip(0)
        _,jvp = torch.func.jvp(model,(x,t),(dx,dt))
        eps = 1.e-5
        diff = (model(x+eps*dx,t+eps*dt)-model(x-eps*dx,t-eps*dt))/(2*eps)
        torch.testing.assert_close(jvp,diff,atol=1.e-7,rtol=1.e-6)
        _,single = torch.func.jvp(model.float(),(x.float(),t.float()),(dx.float(),dt.float()))
        torch.testing.assert_close(single,jvp.float(),atol=2.e-5,rtol=2.e-5)

    def test_line_recovery_with_and_without_order(self):
        s = torch.linspace(.1,1.,40,dtype=torch.double).square()[:,None]
        x = s*s.new_tensor([3.,-4.,0.])
        h = s*s.new_tensor([2.,7.])+1
        perm = torch.randperm(len(s),generator=torch.Generator().manual_seed(21))
        for jets in (chain_jets(x,h),local_jets(x[perm],h[perm],8)):
            model = Response(jets,self.step,'patch')
            torch.testing.assert_close(model(x,s*.1),h,atol=1.e-9,rtol=1.e-9)
        with self.assertRaises(ValueError):
            chain_jets(x*0,h)

    def test_readout_uses_sorted_supports_and_preserves_affine_maps(self):
        z = torch.linspace(-1.,1.,41,dtype=torch.double)[:,None]
        z = z[torch.randperm(len(z),generator=torch.Generator().manual_seed(42))]
        direction = z.new_tensor([1.,-2.,3.])
        change = z.new_tensor([4.,-3.])
        h,y = z*direction+1,z*change-2
        keep = torch.cat((z<.2,z>-.2),1)
        f = [(z,h),(-z,h)]
        decoder = regress(f,y,keep)
        left = h[keep[:,0]][z[keep[:,0],0].argsort()][1:-1:2]
        torch.testing.assert_close(decoder.centers[:len(left)],left)
        # Include points beyond both training endpoints and a float32 JVP.
        t = torch.tensor([[-1.1],[.25],[1.15]])
        out,jvp = torch.func.jvp(lambda s: decoder(s*direction.float()+1),(t,),(torch.ones_like(t),))
        torch.testing.assert_close(out,t*change.float()-2)
        torch.testing.assert_close(jvp,change.float().expand_as(out))
        with self.assertRaises(ValueError):
            regress(f,y,keep & (z>.8))


if __name__=='__main__':
    unittest.main()
