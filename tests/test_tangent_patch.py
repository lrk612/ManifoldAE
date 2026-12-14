"""Independent projections, derivatives and checkpoint tests for fitted patches."""
from io import BytesIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from tangent_patch import TangentPatch,fit_patches,powers,restore
    from tangent_direct import restore as load_network
    from compact_direct import Conditioned
    from core.model import MoE_AE
    from pilot import smooth


class TangentPatchTests(unittest.TestCase):
    def test_affine_projection_and_jacobian(self):
        # Nonorthogonal columns exercise the scalar, 2x2 and general solves.
        for d in (1,2,3):
            with self.subTest(d=d):
                mat = torch.eye(d+2,d,dtype=torch.double)
                mat[-2] = .4
                mat[-1] = torch.arange(1,d+1)*.3
                curve = mat.new_zeros(1,len(powers(d,2)),d+2)
                curve[0,0] = .2
                curve[0,1:d+1] = mat.T
                field = mat.new_zeros(1,curve.size(1),d)
                field[0,1:d+1] = torch.eye(d)
                net = TangentPatch(curve,field,mat.new_tensor(.01),d,2)
                q = torch.linspace(-.15,.15,d+2,dtype=mat.dtype)
                def project(x):
                    return net(x[None],x.new_zeros(1,1))[0]
                inv = torch.linalg.pinv(mat)
                torch.testing.assert_close(project(q+.2),inv@q)
                torch.testing.assert_close(torch.func.jacfwd(project)(q+.2),inv)

    def test_quartic_mixed_terms(self):
        # The graph x=(u,v,u*v) has an analytic tangent frame.
        terms = powers(2,4)
        a = torch.zeros(1,len(terms),3,dtype=torch.double)
        a[0,1,0] = a[0,2,1] = a[0,terms.index((0,1)),2] = 1.
        b = a.new_zeros(1,len(terms),2)
        b[0,terms.index((0,0,1,1)),0] = 1.
        b[0,terms.index((0,1,1)),1] = 1.
        net = TangentPatch(a,b,a.new_tensor(.01),2,4)
        u,v = .1,-.2
        x = a.new_tensor([[u,v,u*v]])
        def project(z):
            return net(z,z.new_zeros(1,1))
        y,dy = torch.func.jvp(project,(x,),(a.new_tensor([[1.,0.,v]]),))
        torch.testing.assert_close(y,a.new_tensor([[u*u*v*v,u*v*v]]),atol=1e-10,rtol=1e-7)
        torch.testing.assert_close(dy,a.new_tensor([[2*u*v*v,v*v]]),atol=1e-10,rtol=1e-7)

    def test_overlapping_planes_and_noise(self):
        # A common tangent coordinate cancels from the two patch logits.
        a = torch.tensor([[[0.,0.],[1.,0.]],[[0.,1.],[1.,0.]]],dtype=torch.double)
        b = a.new_tensor([[[0.],[1.]],[[2.],[1.]]])
        net = TangentPatch(a,b,a.new_tensor(.1),1,1)
        x = torch.linspace(-.3,.3,513,dtype=a.dtype)[:,None]
        y,sigma = x+.5,x+.6
        query = torch.cat((x,y),1)
        p = torch.sigmoid((y-.5)/(sigma.square()+.01))
        torch.testing.assert_close(net(query,sigma),x+2*p)
        torch.testing.assert_close(net(query,sigma[:1]),net(query,sigma[:1].expand_as(sigma)))
        with self.assertRaises(ValueError):
            net(query,sigma[:-1])
        self.assertTrue(torch.autograd.gradcheck(net,(query[::256].requires_grad_(),
                                                      sigma[::256].requires_grad_())))

    def test_fit_and_reload(self):
        u = torch.linspace(-1.,1.,41,dtype=torch.double)[:,None]
        x,h = torch.cat([u,2*u+1],1),torch.cat([3*u,1-u,u],1)
        # Offset queries perpendicular to the line, away from the training samples.
        t = u.new_tensor([[.013],[-.022]])
        ambient = torch.cat([t,2*t+1],1)
        query = ambient+u.new_tensor([.02,-.01])
        sigma = torch.full_like(t,.01)
        for field,expected in [('landmark',torch.cat([3*t,1-t,t],1)),
                               ('ambient',ambient*2**.5)]:
            with self.subTest(field=field):
                net = fit_patches(x,h,1,degree=4,count=3,field=field)
                torch.testing.assert_close(net(query,sigma),expected)
                file = BytesIO()
                torch.save(net.state_dict(),file)
                file.seek(0)
                state = torch.load(file,weights_only=True)
                other = restore(state,1,4)
                torch.testing.assert_close(other(query,sigma),net(query,sigma),rtol=0,atol=0)

    def test_orthogonal_frames_on_two_dimensional_plane(self):
        axis = torch.linspace(-1.,1.,9,dtype=torch.double)
        uv = torch.cartesian_prod(axis,axis)
        x = torch.cat([uv,uv.new_ones(len(uv),1)],1)
        h = torch.stack([uv[:,0],uv[:,1],uv[:,0]*uv[:,1]],1)
        net = fit_patches(x,h,2,degree=2,count=1,orthogonal=True)
        saved = restore(net.state_dict(),2,2)
        q = x.new_tensor([.1,.11,1.25])
        def f(z):
            return saved(z[None],z.new_full((1,1),.01))[0]
        torch.testing.assert_close(f(q),q.new_tensor([.1,.11,.011]))
        torch.testing.assert_close(torch.func.jacfwd(f)(q),
                                   q.new_tensor([[1.,0.,0.],[0.,1.,0.],[.11,.1,0.]]))

    def test_calibrated_surface_model(self):
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(19)
            x = torch.randn(80,64,dtype=torch.double)
            enc = fit_patches(x,x,2,degree=2,count=4)
            delta = Conditioned(enc,1.).delta
            torch.nn.init.normal_(delta[-1].weight)
            moe = smooth(MoE_AE(64,2,4),6.)
            state = dict(enc=enc.state_dict(),degree=2,d=2,K=4,mean=x.new_zeros(64),
                         radius=1.,axes=torch.eye(64),moe=moe.state_dict(),delta=delta.state_dict(),
                         dec=dict(omega=torch.randn(64,15),readout=torch.randn(95,64)))
            net = load_network(torch.nn.Identity(),state).double()
            base = load_network(torch.nn.Identity(),state,False).double()
            q = x[:8]
            t = q.new_full((len(q),1),.99)
            torch.testing.assert_close(net(.99*q,t)[0],base(.99*q,t)[0],rtol=0.,atol=0.)
            t = t-.16
            h = net.autoencoder.encode(q,t)
            self.assertFalse(torch.equal(h,base.autoencoder.encode(q,t)))
            w = net.moe.gate(h).softmax(1)
            f = [e(h) for e in net.moe.experts]
            self.assertTrue(all(z.size(1)==2 for _,z in f))
            y = torch.stack([net.autoencoder.decode(v) for v,_ in f],1)
            torch.testing.assert_close(net(q,t)[0],(w[...,None]*y).sum(1))
            torch.testing.assert_close(net(q,t,hard=True)[0],y[torch.arange(len(q)),w.argmax(1)])


if __name__=='__main__':
    unittest.main()
