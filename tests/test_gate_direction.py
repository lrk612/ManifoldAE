"""Independent primal regression and inference checks for frozen-gate corrections."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from core.model import MoE_AE
    from gate_direction import fit,prepare,solve,target
    from patch_model import Model
    from scale_fit import identity


def primal(A,G,index,unit,b):
    # Each scalar observation has a row vec(A[i] outer unit[i]).
    rows = (A[index,:,None]*unit[:,None,:]).flatten(1)
    metric = torch.kron(G,torch.eye(unit.size(1),dtype=A.dtype))
    size = (rows*torch.linalg.solve(metric,rows.T).T).sum(1).mean()
    lhs = rows.T@rows+.01*size.clamp_min(1.e-12)*metric
    return torch.linalg.solve(lhs,rows.T@b).reshape(A.size(1),-1)


class Line(nn.Module):
    def encode(self,x,t):
        return x/t

    def decode(self,h):
        return torch.stack((h[:,0],h[:,1].relu()),1)


class GateDirectionTests(unittest.TestCase):
    @torch.no_grad()
    def setUp(self):
        u = torch.arange(-19,20,2,dtype=torch.double)/20
        self.x = torch.stack((u,torch.ones_like(u)),1)
        with torch.random.fork_rng(devices=[]):
            moe = MoE_AE(2,1,2).double()
            moe.gate = nn.Linear(2,2,bias=False).double()
            moe.gate.weight.copy_(u.new_tensor([[1.,0.],[0.,0.]]))
            for e,sign in zip(moe.experts,(1.,-1.)):
                e.encoder = nn.Linear(2,1,bias=False).double()
                e.encoder.weight.copy_(u.new_tensor([[1.,0.]]))
                e.decoder = nn.Linear(1,2).double()
                e.decoder.weight.zero_()
                e.decoder.bias.copy_(sign*u.new_tensor([.75,.2]))
        self.net = Model(Line(),moe).eval().requires_grad_(False)

    def test_solve_matches_primal_with_repeated_constraints(self):
        rng = torch.Generator().manual_seed(23)
        A = torch.randn(13,4,dtype=torch.double,generator=rng)
        G = A.T@A+.5*torch.eye(4,dtype=A.dtype)
        chol = torch.linalg.cholesky(G)
        idx = torch.tensor([2,1,1,5,2,4,10])
        unit = nn.functional.normalize(torch.randn(len(idx),3,dtype=A.dtype,generator=rng))
        unit[4] = unit[0]
        rhs = torch.arange(1,len(idx)+1,dtype=A.dtype)/10
        torch.testing.assert_close(solve(A,chol,idx,unit,rhs),primal(A,G,idx,unit,rhs))
        empty = solve(A,chol,idx[:0],unit[:0],rhs[:0])
        torch.testing.assert_close(empty,A.new_zeros(4,3))

    @torch.no_grad()
    def test_target_pairs_normals_with_residuals_and_caps_motion(self):
        x = self.x.new_tensor([[.2,.4],[.5,-.02],[.4,0.],[.3,.1]])
        y = x.clone()
        y[:,1] = 0.
        want = x.new_tensor([[0.,.15,.2],[0.,.2,0.],[0.,.2,0.],[0.,0.,0.]])
        # Both other experts are short of their requested margin on row zero.
        with torch.random.fork_rng(devices=[]):
            gate = self.net.moe.gate = nn.Linear(2,3).double()
        gate.bias.zero_()
        gate.weight.copy_(x.new_tensor([[0.,0.],[-3.,-4.],[-2.,0.]]))
        idx,n,v,b = target(self.net,x,y,want)
        self.assertEqual(idx.tolist(),[0,0,1])
        torch.testing.assert_close(n,x.new_tensor([[-.6,-.8],[-1.,0.],[-.6,-.8]]))
        torch.testing.assert_close(v,x.new_tensor([[0.,1.],[0.,1.],[0.,-1.]]))
        # The final raw step is 1.2/5, but the residual norm is only .02.
        torch.testing.assert_close(b,x.new_tensor([.05,.05,.02]))
        gate.weight.zero_()
        gate.bias[1:] = -1.
        self.assertEqual(len(target(self.net,x,y,want)[0]),0)

    def test_no_deficits_leave_all_corrections_zero(self):
        self.net.moe.gate.weight.zero_()
        maps,rows = fit(self.net,self.x)
        self.assertTrue(all(r['constraints']==r['second']==0 for r in rows))
        for layers in maps.values():
            for layer in layers:
                torch.testing.assert_close(layer(self.x[:,:1]),torch.zeros_like(self.x))

    def test_pairing_and_second_normal_fit(self):
        maps,rows = fit(self.net,self.x)
        for row in rows:
            self.assertEqual((row['n'],row['pairs'],row['constraints'],row['outside']),(15,10,10,10))
        for k,sign in enumerate((1.,-1.)):
            # The same ten shared sites and target lengths drive both directions.
            u = self.x[sign*self.x[:,0]>-.5]
            idx = torch.where(u[:,0].abs()<.5)[0]
            y = u.new_tensor([sign*.75,.2 if k==0 else 0.]).expand_as(u)
            v = nn.functional.normalize(u[idx]-y[idx])
            n = u.new_tensor([-sign,0.]).expand_as(v)
            b = .5-.5*(sign*u[idx,0]).relu()
            A = maps['normal'][k].design(u[:,:1])
            G = A.T@A
            G.diagonal().add_(.01*G.diagonal().mean())
            W = primal(A,G,idx,n,b)
            # After applying W, only positive deficits should drive the next solve.
            remain = b-(A[idx]@W*n).sum(1)
            keep = remain>0
            self.assertTrue(keep.any())
            twice = W+primal(A,G,idx[keep],n[keep],remain[keep])
            expected = dict(normal=W,residual=primal(A,G,idx,v,b),twice=twice)
            for tag,coef in expected.items():
                torch.testing.assert_close(maps[tag][k].coef.flatten(0,1),coef)

    def test_install_keeps_gate_codes_and_decodes_before_mixing(self):
        net,x = self.net,self.x
        maps,_ = fit(net,x)
        states = {t:[layer.state_dict() for layer in layers] for t,layers in maps.items()}
        cfg = SimpleNamespace(weights='unused')
        with patch.object(torch,'load',return_value=dict(digest=identity(net,x),maps=states)):
            models = prepare(cfg,dict(base=net),x)
            with self.assertRaises(ValueError):
                prepare(cfg,dict(base=net),x.flip(0))
        t = x.new_tensor([[.7],[.95],[.99]])
        u = x.new_tensor([[-.31,.2],[.04,.07],[.49,-.1]])
        h = net.autoencoder.encode(t*u,t)
        p = net.moe.gate(h).softmax(1)
        for tag,layers in maps.items():
            model = models[tag]
            v = model.autoencoder.encode(t*u,t)
            torch.testing.assert_close(model.moe.gate(v),net.moe.gate(h))
            observations = []
            for k,e in enumerate(model.moe.experts):
                f,z = net.moe.experts[k](h)
                torch.testing.assert_close(e.encoder(v),z)
                observations.append(net.autoencoder.decode(f)+layers[k](z))
            for hard in (False,True):
                w = nn.functional.one_hot(p.argmax(1),2).to(x) if hard else p
                y = (w[:,:,None]*torch.stack(observations,1)).sum(1)
                torch.testing.assert_close(model(t*u,t,hard),(y,w[:,:,None]))


if __name__=='__main__':
    unittest.main()
