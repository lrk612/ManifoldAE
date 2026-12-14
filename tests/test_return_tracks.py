"""Check coordinate return and bounded corrections on a two-chart synthetic surface."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import bounded_shift
    import chart_regression
    import chart_selection
    from chart_step import step
    from matched_projection import push,wrap
    from secant_cases import secants
    from core.model import MoE_AE
    from core.phase2 import sampling_prediction
    import observed_step
    from patch_model import Model
    from return_frame import attach
    import return_tracks
    import seam_planes
    from transition_check import _directed
    from verify import encode


class Surface(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = nn.Sequential(nn.ReLU(),nn.Linear(3,3))
        self.decoder[1].weight.copy_(torch.eye(3))
        self.decoder[1].bias.copy_(torch.tensor([-2.,-2.,0.]))

    def encode(self,x,t):
        return x/t+x.new_tensor([2.,2.,0.])

    def decode(self,h):
        return self.decoder(h)

    def forward(self,x,t):
        return self.decode(self.encode(x,t))


class ReturnTrackTests(unittest.TestCase):
    @torch.no_grad()
    def setUp(self):
        u = torch.linspace(-.95,.95,36,dtype=torch.double)
        self.x = torch.stack((u,.3*torch.sin(5*u),.1+.06*u),1)
        # Chart coordinates ignore the third channel. Opposite signs there make
        # averaging before and after the shared ReLU measurably different.
        with torch.random.fork_rng(devices=[]):
            moe = MoE_AE(3,2,2).double()
            moe.gate = nn.Linear(3,2).double()
            moe.gate.weight.zero_()
            moe.gate.weight[0,0] = 1.
            moe.gate.bias.copy_(u.new_tensor([-2.,0.]))
            for e,sign in zip(moe.experts,(1.,-1.)):
                e.encoder = nn.Linear(3,2).double()
                e.encoder.weight.copy_(torch.eye(2,3))
                e.encoder.bias.fill_(-2.)
                e.decoder = nn.Sequential(nn.Linear(2,3)).double()
                e.decoder[0].weight.copy_(u.new_tensor([[.75,0.],[0.,.875],[0.,0.]]))
                e.decoder[0].bias.copy_(u.new_tensor([2.,2.,sign*.15]))
            self.net = Model(Surface().double(),moe).eval().requires_grad_(False)

    def test_return_uses_original_code_for_each_iteration(self):
        # On the training support g(z)=diag(.75,.875) z. The m-th corrected
        # return differs from the identity by -(I-Dg)^(m+1).
        for steps in (0,1,2):
            model,rows = attach(self.net,self.x,steps)
            h = encode(model,self.x)
            logits = model.moe.gate(h)
            for k,e in enumerate(model.moe.experts):
                z = self.x[logits.amax(1)-logits[:,k]<.5,:2]
                delta = z.new_tensor([.25,.125])
                y = model.autoencoder.decode(e.decoder(z))
                diff = z*delta.pow(steps+1)
                torch.testing.assert_close(e.encoder(encode(model,y)),z-diff)
                self.assertAlmostEqual(rows[k]['radius'],2*float((z*delta).norm(dim=1).max()))
                self.assertAlmostEqual(rows[k]['return_max'],float(diff.norm(dim=1).max()))
                self.assertAlmostEqual(rows[k]['derivative_max'],.25**(steps+1))
                self.assertEqual((rows[k]['n'],rows[k]['noncontracting']),(len(z),0))
        with self.assertRaises(ValueError):
            attach(self.net,self.x,3)

    def check_model(self,ref,model):
        dtype = next(model.parameters()).dtype
        x = self.x.new_tensor([[-.6,.2,.02],[.13,-.1,.08],[.13,-.1,.85],[.69,.2,.26]],dtype=dtype)
        t = x.new_tensor([[.7],[.94],[.94],[.99]])
        h = ref.autoencoder.encode(t*x,t)
        logits = ref.moe.gate(h)
        p = logits.softmax(1)
        v = model.autoencoder.encode(t*x,t)
        torch.testing.assert_close(model.moe.gate(v),logits)
        self.assertFalse(torch.equal(v[1],v[2]))
        outputs,features = [],[]
        for original,e in zip(ref.moe.experts,model.moe.experts):
            f,z = e(v)
            torch.testing.assert_close(z,original.encoder(h))
            torch.testing.assert_close(z[1],z[2])
            # Two different inputs with one code must decode to one point,
            # including when the decoder is called with that code alone.
            torch.testing.assert_close(f[1],f[2])
            torch.testing.assert_close(f[1:2],e.decoder(z[2:3]))
            features.append(f)
            outputs.append(model.autoencoder.decode(f))
        y = torch.stack(outputs,1)
        expected = (y*p[:,:,None]).sum(1)
        mixed = model.autoencoder.decode((torch.stack(features,1)*p[:,:,None]).sum(1))
        self.assertGreater(float((expected-mixed).abs().max()),.03)
        torch.testing.assert_close(sampling_prediction(model,t*x,t,.65),(expected,p))
        hard,w = sampling_prediction(model,t*x,t,.65,hard=True)
        torch.testing.assert_close(hard,y[torch.arange(len(y)),p.argmax(1)])
        torch.testing.assert_close(w,nn.functional.one_hot(p.argmax(1),2).to(x))
        before = torch.full_like(t,.5)
        early,weights = sampling_prediction(model,before*x,before,.65)
        self.assertIsNone(weights)
        torch.testing.assert_close(early,ref.autoencoder(before*x,before))

    def check_jvp(self,model):
        z = self.x[::9,:2]
        v = z.new_tensor([[.7,-.3]]).expand_as(z)
        for e in model.moe.experts:
            def decode(u):
                return model.autoencoder.decode(e.decoder(u))
            y,dy = torch.func.jvp(decode,(z,),(v,))
            self.assertEqual(y.dtype,torch.double)
            fd = (decode(z+1.e-5*v)-decode(z-1.e-5*v))/2.e-5
            torch.testing.assert_close(dy,fd,rtol=1.e-6,atol=1.e-8)

    def test_shifted_tangent_is_the_decoder_derivative(self):
        x = self.x.double()
        ref = observed_step.update(self.net,x,x.new_tensor(.05))
        models,_ = bounded_shift.compare(ref,x)
        model = wrap(models['field'])
        h = encode(model,x)
        for e in model.moe.experts:
            origin = e.encoder.coordinate
            z = origin(h)
            y = model.autoencoder.decode(e.decoder(z))
            J = torch.func.jacrev(lambda u:model.autoencoder.decode(e.decoder(u)).sum(0))(z).movedim(0,1)
            expected = z+step(J,x-y,origin.radius)
            torch.testing.assert_close(e.encoder(h),expected)
            self.assertEqual(z.size(1),2)
            # Differentiate through the updated coordinate, not just its last layer.
            fn = lambda v:e.encoder(encode(model,v))
            v = x.roll(1,1)
            _,d = torch.func.jvp(fn,(x,),(v,))
            fd = (fn(x+1.e-5*v)-fn(x-1.e-5*v))/2.e-5
            torch.testing.assert_close(d,fd,atol=1.e-7,rtol=1.e-5)
        p = ref.moe.gate(encode(ref,x)).softmax(1)
        ys = torch.stack([model.autoencoder.decode(e(h)[0]) for e in model.moe.experts],1)
        soft,_ = model(.99*x,x.new_full((len(x),1),.99))
        torch.testing.assert_close(soft,(p[:,:,None]*ys).sum(1))
        layer,_ = bounded_shift.blank(x)
        y,T = push(layer,x,x[:,:,None])
        torch.testing.assert_close(y,x)
        torch.testing.assert_close(T,x[:,:,None])

    def test_chord_violations_and_collisions_are_different(self):
        x = torch.tensor([[0.,0.],[1.,0.],[0.,2.]],dtype=torch.double)
        models = dict(base=x,reverse=-x,zero=x*0,small=x*.05,stretched=x*2.1)
        a = list(secants(x,models,block=1))
        self.assertEqual(a,list(secants(x,models,block=20)))
        for r in a:
            self.assertEqual(r['pairs'],3)
        _,rev,zero,small,large = a
        self.assertEqual((rev['added'],rev['nonpositive'],rev['obstructed'],rev['collapsed']),(3,3,3,0))
        self.assertEqual((zero['bad'],zero['compressed'],zero['collapsed']),(3,3,3))
        self.assertEqual((small['bad'],small['collapsed']),(0,0))
        self.assertEqual((large['bad'],large['obstructed'],large['nonpositive']),(3,0,0))

    def test_chart_decisions_are_frozen_on_training(self):
        base = dict(accepted=1,mse=.1,errors=2,bad=3,outside=5,tie_errors=2)
        candidates = dict(base=base,second=dict(base,mse=.002,bad=4),
                          field=dict(base,mse=.001,accepted=0),margin=dict(base,mse=.01),
                          aligned=dict(base,mse=.02,tie_errors=1))
        chosen = chart_selection.decide(candidates)
        self.assertEqual(chosen,dict(admit='second',preserve='aligned'))
        log = [dict(expert=i,tag=t,admit=int(t=='second'),preserve=int(t=='aligned'))
               for i in range(2) for t in candidates]
        self.assertEqual(chart_selection.assignments(log,2),{k:[v,v] for k,v in chosen.items()})
        with self.assertRaises(ValueError):
            chart_selection.assignments(log+[log[1]],2)
        ref = observed_step.update(self.net,self.x,self.x.new_tensor(.05))
        def signature(track):
            return chart_selection.fingerprint(ref,self.x,[track])
        key = signature(self.x)
        self.assertNotEqual(key,signature(self.x.flip(0)))
        ref.moe.experts[0].encoder.strength = .5
        self.assertNotEqual(key,signature(self.x))

    def test_selected_charts_and_directed_derivatives(self):
        x = self.x[::4]
        ref = observed_step.update(self.net,self.x,self.x.new_tensor(.05))
        fitted,_ = bounded_shift.compare(ref,self.x)
        net = chart_selection.apply(fitted,['base','aligned'])
        predictions = []
        for i,expected in enumerate((ref,wrap(fitted['margin']))):
            def branch(model):
                f,z = model.moe.experts[i](encode(model,x))
                return model.autoencoder.decode(f),z
            y,z = branch(net)
            torch.testing.assert_close((y,z),branch(expected))
            predictions.append(y)
        p = ref.moe.gate(encode(ref,x)).softmax(1)
        soft,_ = net(.99*x,x.new_full((len(x),1),.99))
        torch.testing.assert_close(soft,(torch.stack(predictions,1)*p[:,:,None]).sum(1))
        src = torch.arange(len(x))%2
        values,lost = seam_planes.evaluate(net,x,src,1-src,2)
        for i in (0,1):
            mask = src==i
            y,stats = _directed(net,i,1-i,encode(net,x[mask]),1.)
            torch.testing.assert_close(values[mask,0],stats['transition_c1'])
            logits = net.moe.gate(encode(net,y))
            self.assertTrue(torch.equal(lost[mask],logits.amax(1)-logits[:,1-i]>=.5))

    def test_orthogonal_energy_and_peak_location(self):
        a = torch.eye(2,dtype=torch.double)
        source = a[:,:1].expand(3,2,1)
        target = a[:,[0,1,1]].T.unsqueeze(2)
        C = a.new_tensor([3.,0.,1.])[:,None,None]
        scores = seam_planes.decompose(source,target,C)
        expected = a.new_tensor([[2.,0.,2.],[1.,1.,0.],[2.**.5,1.,1.]])
        torch.testing.assert_close(scores,expected)
        stats = seam_planes.summarize(scores,torch.tensor([True,False,False]))
        self.assertEqual((stats['outside'],stats['plane_peak'],stats['tangent_peak']),(1,0.,2.))
        with self.assertRaises(ArithmeticError):
            seam_planes.decompose(source,target*0,C)

    def test_nested_return_on_both_parents(self):
        ref = observed_step.update(self.net,self.x,self.x.new_tensor(.05))
        layer = chart_regression.regress(self.x[:,:2],.02*self.x,1)
        local = chart_regression.install(ref,[layer,layer],3)
        parents = dict(base=ref,local=local)
        with patch.object(return_tracks.spatial_fit,'prepare',return_value=parents):
            models,rows = return_tracks.compare(None,{},self.x)
        self.assertEqual(set(models),{'base','local','base_1','base_2','local_1','local_2'})
        self.assertEqual(len(rows),12)
        for tag,model in models.items():
            with self.subTest(tag=tag):
                self.check_model(ref,model)
                self.check_jvp(model)

    def test_shifted_models_with_observation_encoder(self):
        self.net.moe.experts[0].decoder[0].bias[0] += .35
        x = self.x.float()
        ref = observed_step.update(self.net.float(),x,x.new_tensor(.05))
        h = encode(ref,x)
        initial = ref.autoencoder.decode(ref.moe.experts[0](h)[0])
        models,rows = bounded_shift.compare(ref,x)
        self.assertEqual(set(models),{'base','code','field','margin'})
        self.assertTrue(any(r['normals'] for r in rows if r['tag']=='margin'))
        for tag,model in models.items():
            with self.subTest(tag=tag):
                self.check_model(ref,model)
                y = model.autoencoder.decode(model.moe.experts[0](h)[0])
                if tag=='base':
                    torch.testing.assert_close(y,initial)
                else:
                    self.assertGreater(float((y-initial).abs().max()),1.e-5)
        for model in models.values():
            self.check_jvp(model.double())


if __name__=='__main__':
    unittest.main()
