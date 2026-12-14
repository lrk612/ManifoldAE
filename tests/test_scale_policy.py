"""Held-out scale selection and exact decoder-cache replay, entirely in memory."""
import copy
from io import BytesIO
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import scale_fit
    from scale_policy import choose,crossing,policies,scaled
    from chart_tracks import archive
    from core.model import MoE_AE
    from patch_model import Model
    from verify import encode


def row(k=0,fold=0,dot=0.,square=0.,**limits):
    r = dict(expert=k,fold=fold,dot=dot,square=square,cap=1.,tie_cap=1.,added=0,need=0.)
    r.update(limits)
    return r


class PolicyTests(unittest.TestCase):
    def test_tie_threshold_in_both_directions(self):
        def bounds(a,b):
            u = torch.tensor([[a]],dtype=torch.double)
            return crossing(u,u.new_tensor([[b]]))
        self.assertAlmostEqual(bounds(1.,-2.)['tie_cap'],2/3)
        self.assertAlmostEqual(bounds(2.,-1.)['need'],1/3)
        self.assertEqual(bounds(1.,2.)['tie_cap'],0.)
        self.assertEqual(bounds(2.,1.)['need'],1.)
        self.assertEqual(bounds(1.,-1.),dict(ties=1,tie_cap=1.,need=0.))
        with self.assertRaises(ArithmeticError):
            bounds(0.,float('nan'))

    def test_pooled_objective_and_separate_expert_constraints(self):
        log = [row(0,0,-.25,1.),row(1,0,-.2,2.,need=.2),
               row(1,1,-.3,4.),row(0,1,-2.75,3.,tie_cap=.8)]
        a,b = policies(log,2)
        # Pool sums before minimizing. Averaging the two expert optima differs.
        self.assertAlmostEqual(a['shared'],3.5/10.)
        self.assertEqual(a['shared'],b['shared'])
        self.assertEqual(a['screen'],.75)
        self.assertAlmostEqual(b['least'],.5/6.)
        self.assertEqual(b['screen'],.2)
        for invalid in (log[:-1],log+[row(2,0)],log[:-1]+[log[0]]):
            with self.assertRaises(ValueError):
                policies(invalid,2)

    def test_zero_fit_strict_secants_and_conflicts(self):
        self.assertEqual(choose([row()])['screen'],0.)
        self.assertEqual(choose([row(dot=-2.,square=1.,added=1)])['screen'],.999)
        s = choose([row(cap=.4,added=1),row(fold=1,need=.8)])
        self.assertEqual(s['conflict'],1)
        self.assertAlmostEqual(s['screen'],.999*.4)
        for invalid in (row(cap=1.1),row(need=-.1),row(tie_cap=float('nan')),row(square=-1.)):
            with self.assertRaises(ValueError):
                choose([row(square=2.),invalid])


class Plane(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = nn.Sequential()

    def encode(self,x,t):
        return x/t

    def decode(self,h):
        return h


class CacheTests(unittest.TestCase):
    @classmethod
    @torch.no_grad()
    def setUpClass(cls):
        with torch.random.fork_rng(devices=[]):
            moe = MoE_AE(2,1,2)
            moe.gate = nn.Identity()
            for sign,e in zip((1.,-1.),moe.experts):
                e.encoder = nn.Linear(2,1)
                e.encoder.weight.copy_(torch.tensor([[1.,sign]]))
                e.encoder.bias.fill_(.01*sign)
                e.decoder = nn.Sequential(nn.Linear(1,2))
                e.decoder[0].weight.copy_(torch.tensor([[1.],[0.]]))
                e.decoder[0].bias.copy_(torch.tensor([0.,.01*sign]))
            cls.net = Model(Plane(),moe).double().eval().requires_grad_(False)
        u = torch.linspace(-1.,1.,64,dtype=torch.double)
        cls.x = x = torch.stack((u,0*u),1)
        full = archive(x,[x[None]])
        a,b = x[::2],x[1::2]
        folds = [(v,archive(v,[v[None]]),[w[None]]) for v,w in ((a,b),(b,a))]
        # Exercise actual cross-fitting, serialization and weights-only loading.
        buffer = BytesIO()
        with patch.object(scale_fit,'OUT') as root,patch.object(scale_fit,'table'), \
                patch.object(scale_fit,'inputs',return_value=(cls.net,None,x,None,None,None)), \
                patch.object(scale_fit.scale_data,'training',return_value=(full,folds)):
            root.__truediv__.return_value.__truediv__.return_value = buffer
            scale_fit.run(SimpleNamespace(tag='toy'))
        cls.saved = buffer.getvalue()
        raw = scale_fit.observed_step.variants(cls.net,x)[0]['raw_safe']
        cls.direct,_ = scale_fit.variants(raw,x,full,penalty=scale_fit.scale_jet.terms(raw,full),
                                          tags=scale_fit.scale_jet.TAGS)

    def load(self,net,x,cache=None):
        with patch.object(scale_fit,'OUT') as root:
            root.__truediv__.return_value.__truediv__.return_value = BytesIO(cache or self.saved)
            return scale_fit.build(net,x,'toy')

    def test_replay_and_decoder_only_scaling(self):
        models = self.load(self.net,self.x)
        x = self.x[20:44]
        t = torch.linspace(.55,.99,len(x),dtype=x.dtype)[:,None]
        for key,model in self.direct.items():
            torch.testing.assert_close(models[key](t*x,t),model(t*x,t),rtol=0.,atol=0.)
        scales = torch.load(BytesIO(self.saved),weights_only=True)['scales']
        for key in ('shared','least','screen','screen_c1'):
            source,policy = ('tangent','screen') if key=='screen_c1' else ('noise_cov',key)
            for i,e in enumerate(models[key].moe.experts):
                original = self.direct[source].moe.experts[i].decoder.correction.coef
                torch.testing.assert_close(e.decoder.correction.coef,original*scales[source][i][policy])
        full,raw = models['noise_cov'],models['base']
        scales = [dict(expert=0,s=.25),dict(expert=1,s=0.)]
        net = scaled(full,scales,'s')
        h = encode(raw,x)
        torch.testing.assert_close(encode(net,x),h)
        torch.testing.assert_close(net.moe.gate(h),raw.moe.gate(h))
        for i,e in enumerate(net.moe.experts):
            f,z = raw.moe.experts[i](h)
            g,w = e(h)
            torch.testing.assert_close(z,w)
            delta = full.moe.experts[i].decoder.correction(z)
            self.assertGreater(float(delta.norm()),.01)
            torch.testing.assert_close(net.autoencoder.decode(g),raw.autoencoder.decode(f)+scales[i]['s']*delta)
        for invalid in (scales[::-1],scales[:1],[scales[0],dict(expert=1,s=1.1)]):
            with self.assertRaises(ValueError):
                scaled(full,invalid,'s')

    def test_wrong_weights_training_order_and_invalid_steps(self):
        changed = copy.deepcopy(self.net)
        changed.moe.experts[0].encoder.bias.add_(.001)
        with self.assertRaises(ValueError):
            self.load(changed,self.x)
        with self.assertRaises(ValueError):
            self.load(self.net,self.x.flip(0))
        for key,value in [('alpha',1.1),('variance',0.),('variance',3.),('expert',1),('radius',.1)]:
            state = torch.load(BytesIO(self.saved),weights_only=True)
            state['steps'][0][key] = value
            buffer = BytesIO()
            torch.save(state,buffer)
            with self.subTest(key=key),self.assertRaises(ValueError):
                self.load(self.net,self.x,buffer.getvalue())
