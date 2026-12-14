"""Independent tests of latent distances and the intrinsic gate projection."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import latent_probe as probe
    import junction
    from noise import Corrected,NoiseEncoder
    from chart_step import step
    from observed_step import update
    from pilot import MoE_BottleneckNet,smooth


class JunctionTests(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(123)
        self.sample = lambda *shape:torch.randn(*shape,generator=g,dtype=torch.double)

    def network(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(57)
            net = MoE_BottleneckNet(6,8,intrinsic_dim=2,n_experts=3)
        return smooth(net.double(),4.).eval().requires_grad_(False)

    def test_affine_basis_and_observation_units(self):
        x,z = self.sample(26,6),self.sample(26,2)
        p,t = self.sample(9,6),self.sample(9,2)
        def slopes(x,z,p,t):
            center,W = probe.normalize(x,z)
            return torch.pdist((t-center)@W)/torch.pdist(p)
        A = z.new_tensor([[1.,5.],[.3,-.2]])
        b = self.sample(1,2)
        original = slopes(x,z,p,t)
        changed = slopes(7*x+1,z@A+b,7*p+1,t@A+b)
        torch.testing.assert_close(original,changed,atol=1.e-12,rtol=1.e-12)
        # Compare to training covariance directly, without the fitted SVD.
        i,j = torch.triu_indices(len(p),len(p),1)
        diff = t[i]-t[j]
        factor = x.var(0).sum()/z.size(1)
        ref = ((diff@torch.linalg.inv(torch.cov(z.T)))*diff).sum(1)*factor
        torch.testing.assert_close(original.square(),ref/torch.pdist(p).square())

    def test_training_rank_loss(self):
        x = self.sample(9,6)
        for z in (x[:,:1].expand(-1,2),x[:2,:2],torch.zeros_like(x)):
            with self.assertRaises(ValueError):
                probe.normalize(x[:len(z)],z)

    def test_pair_counts_across_blocks(self):
        p = torch.arange(9,dtype=torch.double)[:,None]
        p[7] = p[1]
        z = p.new_tensor([0.,.002,0.,.5,1.,3.,3.05,2.,4.])[:,None]
        y = p.clone()
        y[2::2] += 4.
        # Dense independent reference. The repeated observation has distinct codes.
        dx = torch.pdist(p)
        keep = dx>1.e-12
        bad = torch.pdist(y-p)[keep]>=dx[keep]
        slope = torch.pdist(z)[keep]/dx[keep]
        small = slope<.1
        frame = (z.new_zeros(1),z.new_ones(1,1))
        for block in (1,3,4,256):
            row = probe.count(p,z,y,frame,block)
            self.assertEqual(row,dict(pairs=35,bad=int(bad.sum()),small=int(small.sum()),
                                      bad_small=int((small&bad).sum()),flat=1,
                                      severe=int((bad&(slope<.01)).sum()),
                                      minimum=float(slope.min()),minimum_bad=float(slope[bad].min())))
        self.assertIsNone(probe.count(p,z,p,frame)['minimum_bad'])
        self.assertIsNone(probe.count(p[:0],z[:0],p[:0],frame)['minimum'])

    def test_score_frame_matches_reverse_mode(self):
        net = self.network()
        y,B = self.sample(5,6),self.sample(5,6,2)
        t = y.new_full((len(y),1),.99)
        base,gate = net.autoencoder,net.moe.gate
        score,J = junction.scores(base,gate,y,B)
        v = y.clone().requires_grad_(True)
        exact = gate(base.encode(.99*v,t))
        torch.testing.assert_close(score,exact)
        grad = [torch.autograd.grad(col.sum(),v,retain_graph=True)[0] for col in exact.T]
        torch.testing.assert_close(J,torch.stack(grad,1)@B,atol=1.e-12,rtol=1.e-12)

    def test_projection_against_pairwise_least_squares(self):
        # Weighted score variance equals the sum over unordered logit differences.
        for d in (1,2,3):
            B,r = self.sample(6,6,d),self.sample(6,6)
            J,delta,p = self.sample(6,4,d),self.sample(6,4),self.sample(6,4).softmax(1)
            radius,weight = 11.,1.3
            i,j = torch.triu_indices(4,4,1)
            w = (p[:,i]*p[:,j]).sqrt()*(.05*radius*weight)
            ridge = (.01*B.square().sum((1,2))/d+1.e-12).sqrt()
            design = torch.cat((B,(J[:,i]-J[:,j])*w[:,:,None],
                                ridge[:,None,None]*torch.eye(d,dtype=B.dtype)),1)
            for point in (True,False):
                target = torch.cat((r*int(point),(delta[:,i]-delta[:,j])*w,r.new_zeros(len(r),d)),1)
                u = torch.linalg.lstsq(design,target[:,:,None]).solution
                expected = u.squeeze(-1)/torch.sqrt(1.+(B@u).square().sum(1)/(.05*radius)**2)
                actual = junction.solve(B,r,J,delta,p,radius,weight,point)
                torch.testing.assert_close(actual,expected,atol=1.e-11,rtol=1.e-11)
                other = junction.solve(B,r,J+self.sample(6,1,d),delta+self.sample(6,1),
                                       p,radius,weight,point)
                torch.testing.assert_close(actual,other,atol=1.e-11,rtol=1.e-11)
            torch.testing.assert_close(junction.solve(B,r,J,delta,p,radius,0.,True),
                                       step(B,r,radius),atol=1.e-11,rtol=1.e-11)

    def test_projected_soft_and_hard(self):
        x = self.sample(7,6)
        t = torch.linspace(.53,.99,len(x),dtype=x.dtype)[:,None]
        ref = update(self.network(),x,x.new_tensor(.03))
        h = ref.autoencoder.encode(x,t)
        p = ref.moe.gate(h).softmax(1)
        for net in junction.models(ref).values():
            y = []
            for e in net.moe.experts:
                z = e.encoder(h)
                self.assertEqual(z.shape,(len(x),2))
                y.append(net.autoencoder.decode(e.decoder(z)))
            y = torch.stack(y,1)
            soft,w = net(x,t)
            hard,v = net(x,t,hard=True)
            top = p.argmax(1)
            torch.testing.assert_close(w[:,:,0],p)
            torch.testing.assert_close(v[:,:,0],torch.nn.functional.one_hot(top,p.size(1)).to(p))
            torch.testing.assert_close(soft,(p[:,:,None]*y).sum(1))
            torch.testing.assert_close(hard,y[torch.arange(len(x)),top])

    def test_calibrated_frame_and_no_switches(self):
        net = self.network()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(15)
            adapter = NoiseEncoder(6).double()
            adapter.net[-1] = torch.nn.Linear(128,8).double()
        base = Corrected(net,adapter)
        y,B = self.sample(4,6),self.sample(4,6,2)
        t = y.new_full((len(y),1),.99)
        def fn(x):
            return net.moe.gate(base.encode(t*x,t))
        v,J = junction.scores(base,net.moe.gate,y,B)
        torch.testing.assert_close(fn(y),v)
        for b,j in zip(B.unbind(2),J.unbind(2)):
            torch.testing.assert_close(torch.func.jvp(fn,(y,),(b,))[1],j)
        row = probe.handoff(net,y[None,:1].expand(1,4,6),1.)
        self.assertEqual(row['n'],0)
        self.assertIsNone(row['fail_leverage'])

    def test_nested_coordinate_derivative(self):
        x,v = self.sample(5,6),self.sample(5,6)
        t = x.new_full((len(x),1),.9)
        net = junction.install(update(self.network(),x,x.new_tensor(.05)),1.,True)
        e = net.moe.experts[0]
        def response(p):
            z = e.encoder(net.autoencoder.encode(p,t))
            return net.autoencoder.decode(e.decoder(z))
        _,velocity = torch.func.jvp(response,(x,),(v,))
        eps = 1.e-5
        central = (response(x+eps*v)-response(x-eps*v))/(2*eps)
        torch.testing.assert_close(velocity,central,atol=1.e-8,rtol=1.e-6)


if __name__=='__main__':
    unittest.main()
