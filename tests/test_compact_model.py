"""Held-out Fourier accuracy and teacher-free compact inference."""
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from compact_model import DenseDecoder,DenseEncoder,compact,fit_fourier
    from core.model import MoE_AE
    from pilot import smooth
    from poly_encoder import fit_encoder


def arc(s):
    return torch.cat(((2*s).cos(),(2*s).sin()),1)


class CompactModelTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.random.set_rng_state,torch.random.get_rng_state())
        torch.default_generator.manual_seed(14)
        self.s = torch.linspace(-1,1,256,dtype=torch.double)[:,None]
        self.f = self.s*torch.eye(64,dtype=self.s.dtype)[:1]
        self.x = arc(self.s)
        self.k = (self.s[:,0]>0).long()
        # Opposite orientations and overlapping local coordinate ranges.
        self.z = torch.where(self.k[:,None].bool(),.95-self.s,self.s+1)

    def test_fourier_unseen_midpoints_and_selection_after_shuffle(self):
        dec,records = fit_fourier(self.f,self.x,self.z,self.k,seed=13,width=24)
        mid = (self.f[1:]+self.f[:-1])/2
        torch.testing.assert_close(dec(mid),arc(mid[:,:1]),atol=1.e-4,rtol=0)
        limit = 1.02*min(r['validation'] for r in records)
        chosen = min(r['freq'] for r in records if r['validation']<=limit)
        self.assertEqual([r['freq'] for r in records if r['chosen']],[chosen])
        p = torch.randperm(len(self.s))
        other,log = fit_fourier(self.f[p],self.x[p],self.z[p],self.k[p],seed=13,width=24)
        self.assertEqual([r['freq'] for r in log if r['chosen']],[chosen])
        torch.testing.assert_close(other.omega,dec.omega)
        torch.testing.assert_close(other(mid),dec(mid))

    @torch.no_grad()
    def test_standalone_reload_and_soft_observation_mixture(self):
        obs = nn.functional.pad(self.x,(0,62))
        enc = fit_encoder(obs,self.f,True,16)
        dec,_ = fit_fourier(self.f,obs,self.z,self.k,seed=13,width=24)
        moe = smooth(MoE_AE(64,1,2),6.)
        for expert,offset in zip(moe.experts,(-.65,.65)):
            expert.decoder[-1].weight.zero_()
            expert.decoder[-1].bias.zero_()
            expert.decoder[-1].bias[0] = offset
        axes = torch.eye(65,dtype=torch.double)[:,1:]
        q = torch.linspace(-.1,.2,65,dtype=torch.double)
        radius = 1.4
        t = torch.tensor([[.83],[.9],[.99]])
        x = (q+radius*(obs[::90]@axes.T)).float()*t
        for e,d,encoder,decoder in [('poly','fourier',enc,dec),
                ('mlp_e','mlp_d',DenseEncoder(torch.eye(64),torch.ones(64)),DenseDecoder())]:
            with self.subTest(encoder=e,decoder=d):
                state = dict(q=q,axes=axes,radius=radius,moe=moe.state_dict())
                state[e],state[d] = encoder.state_dict(),decoder.state_dict()
                data = io.BytesIO()
                torch.save(state,data)
                data.seek(0)
                early = nn.Identity()
                net = compact(early,torch.load(data,weights_only=True),e,d)
                self.assertIs(net.autoencoder.early,early)
                self.assertFalse(net.training or any(p.requires_grad for p in net.parameters()))
                v = ((x.double()/t.double()-q)@axes)/radius
                h = encoder(v,(1-t.double())/(t.double()*radius)).float()
                torch.testing.assert_close(net.autoencoder.encode(x,t),h)
                f,w = moe.expert_outputs(h)
                def decode(a):
                    return (q+radius*(decoder(a).double()@axes.T)).float()
                branches = torch.stack([decode(a) for a in f.unbind(1)],1)
                expected = (w[...,None]*branches).sum(1)
                torch.testing.assert_close(net(x,t),(expected,w[...,None]))
                k = w.argmax(1)
                hard,_ = net(x,t,hard=True)
                torch.testing.assert_close(hard,branches[torch.arange(len(k)),k])
                if d=='fourier':
                    legacy = decode((w[...,None]*f).sum(1))
                    self.assertGreater(float((expected-legacy).abs().max()),.1)


if __name__=='__main__':
    unittest.main()
