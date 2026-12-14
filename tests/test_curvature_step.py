"""Check training-only curvature estimates and the complete adaptive projection."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import curvature_step as cs
    from chart_step import decode_frame,step
    from core.model import MoE_AE
    from observed_step import update
    from patch_model import Model
    from step_eval import explicit,same_cover
    from verify import encode


class Curve(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = nn.Sequential(nn.Softplus(beta=2.))

    def encode(self,x,t):
        return x/t

    def decode(self,h):
        return self.decoder(h)

    def forward(self,x,t):
        return self.decode(self.encode(x,t))


class CurvatureTests(unittest.TestCase):
    @torch.no_grad()
    def setUp(self):
        u = torch.linspace(.01,1.,38,dtype=torch.double)
        self.x = torch.stack((u,.3*u.square(),.2+.1*u.sin()),1)
        with torch.random.fork_rng(devices=[]):
            moe = MoE_AE(3,2,2).double()
            moe.gate = nn.Linear(3,2).double()
            moe.gate.weight.zero_()
            moe.gate.weight[0,0] = 2.
            moe.gate.bias.copy_(u.new_tensor([-1.,0.]))
            for e,sign in zip(moe.experts,[1.,-1.]):
                e.encoder = nn.Linear(3,2,bias=False).double()
                e.encoder.weight.copy_(torch.eye(2,3))
                e.decoder = nn.Sequential(nn.Linear(2,3)).double()
                e.decoder[0].weight.copy_(u.new_tensor([[1.,0.],[0.,.8],[0.,0.]]))
                e.decoder[0].bias.copy_(u.new_tensor([-.3,-.2,sign*.6]))
        self.ref = update(Model(Curve(),moe),self.x,u.new_tensor(.04))
        self.ref.moe.experts[0].encoder.strength = .5

    def test_training_profile_on_both_stages(self):
        models,records = cs.compare(self.ref,self.x)
        self.assertEqual(list(models),['base','fixed','adaptive','second','damped','light'])
        self.assertEqual(len(records),4)
        self.assertIs(models['base'],self.ref)
        h = encode(self.ref,self.x)
        scores = self.ref.moe.gate(h)
        for row in records:
            k = row['expert']
            v = h[scores.amax(1)-scores[:,k]<.5]
            e = self.ref.moe.experts[k]
            z = e.encoder.initial(v[:,:3]) if row['stage']==1 else models['adaptive'].moe.experts[k].encoder(v)
            # Diagonal decoder: only two Hessian entries are nonzero.
            f = e.decoder(z)
            p = (2*f[:,:2]).sigmoid()
            hess = 2*p*(1-p)*p.new_tensor([1.,.8**2])
            residual = cs.length(self.ref.autoencoder.decode(f)-v[:,:3],e.encoder.radius)
            self.assertEqual(row['n'],len(v))
            self.assertAlmostEqual(row['curvature'],float(hess.norm(dim=1).quantile(.95)))
            self.assertAlmostEqual(row['residual'],float(residual.median()))
            self.assertAlmostEqual(row['fixed_ridge'],1.35*row['curvature']*row['residual'])
        self.assertNotEqual(records[0]['curvature'],records[1]['curvature'])

    def test_capped_ridge_for_dimensions_one_and_two(self):
        r,R = self.x,self.x.new_tensor(.4)
        for d in (1,2):
            B = torch.stack((r.sin(),r.cos()),2)[:,:,:d]
            torch.testing.assert_close(cs.solve(B,r,R,0.),step(B,r,R))
            gram = B.mT@B
            extra = r.norm(dim=1)
            ridge = .01*gram.diagonal(dim1=1,dim2=2).mean(1)+1.e-12+extra
            G = gram+ridge[:,None,None]*torch.eye(d)
            u = torch.linalg.solve(G,B.mT@r[:,:,None])
            expected = u.squeeze(2)/torch.sqrt(1+(B@u).square().sum(1)/(.05*R)**2)
            torch.testing.assert_close(cs.solve(B,r,R,extra),expected)

    def test_fixed_and_adaptive_ridges(self):
        models,records = cs.compare(self.ref,self.x)
        c = self.ref.moe.experts[0].encoder
        r = records[0]
        x = self.x[:8]
        h = encode(self.ref,x)
        z = c.initial(h[:,:3])
        y,B = decode_frame(c.branch,c.shared,z)
        for tag in ('fixed','adaptive','light'):
            gamma = r['light_gamma'] if tag=='light' else r['gamma']
            norm = r['residual'] if tag=='fixed' else cs.length(x-y,c.radius)
            dz = cs.solve(B,x-y,c.radius,gamma*r['curvature']*norm)
            torch.testing.assert_close(models[tag].moe.experts[0].encoder(h),z+.5*dz)

    def test_noisy_soft_and_complete_derivative(self):
        models,_ = cs.compare(self.ref.float(),self.x.float())
        same_cover(models,self.x.float(),.65)
        for m in models.values():
            explicit(m,self.x.float(),.65)
        for tag in ('adaptive','damped'):
            m = models[tag].double()
            for e in m.moe.experts:
                x = self.x[::6]
                v = x.roll(1,1)
                def run(u):
                    return e.encoder(encode(m,u))
                z,Jv = torch.func.jvp(run,(x,),(v,))
                self.assertEqual(z.shape,(len(x),2))
                fd = (run(x+1.e-5*v)-run(x-1.e-5*v))/2.e-5
                torch.testing.assert_close(Jv,fd,rtol=1.e-6,atol=1.e-8)
                torch.testing.assert_close(e(encode(m,x))[0],e.decoder(z))

    def test_flat_decoder_and_empty_chart(self):
        self.ref.autoencoder.base.decoder[0] = nn.ReLU()
        self.ref.moe.gate.gate.bias[0] = -10.
        models,records = cs.compare(self.ref,self.x)
        self.assertEqual([r['n'] for r in records],[0,0,len(self.x),len(self.x)])
        self.assertTrue(all(r['curvature']==0. for r in records))
        h = encode(self.ref,self.x)
        for tag,parent in [('adaptive','base'),('damped','second')]:
            torch.testing.assert_close(models[tag].moe.expert_outputs(h),models[parent].moe.expert_outputs(h))


if __name__=='__main__':
    unittest.main()
