"""CPU checks for paired projection-specific generation."""
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import chord_draw as draw
    from chord_soft import accounting,scores,WeightedGate
    from pilot import MoE_BottleneckNet
    from report import rows
    from sector_split import expand


class TestChordDraw(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(14)
        x = torch.randn(14,64)
        self.ds = SimpleNamespace(high=x,low=x[:,:3],project_down=lambda y:y[:,:3])
        self.start = MoE_BottleneckNet(64,intrinsic_dim=2,n_experts=2).eval()
        self.clean = deepcopy(self.start)
        expand(self.clean,[0])
        self.ck = dict(model=self.start.autoencoder.state_dict(),
                       meta=dict(data_seed=452001,seed=11,mode='diffusion',observations=draw.digest(x)))

    def calibrated(self):
        return draw.calibrated(self.ds,self.ck,self.start,self.clean,452001,11,'cpu')

    def test_weight_tail_preserves_ties_and_soft_dispatch(self):
        s = torch.tensor([[1.,.5,0.],[1.,1.,.5]],dtype=torch.double,requires_grad=True)
        for policy in ('linear','quadratic'):
            v = scores(s,policy)
            self.assertEqual(float((v[0,0]-v[0,1]).detach()),4.5)
            self.assertEqual(float((v[1,1]-v[1,0]).detach()),0.)
            self.assertTrue(torch.autograd.gradcheck(lambda a:scores(a,policy),s))
            clean = deepcopy(self.clean)
            clean.moe.gate = WeightedGate(clean.moe.gate,policy)
            with patch.object(draw,'refit'),patch.object(draw.noise,'local_time',return_value=.3):
                net = draw.calibrated(self.ds,self.ck,self.start,clean,452001,11,'cpu')
            self.assertEqual(draw.verify_soft(net,self.ds.high),0.)
            self.assertEqual(draw.verify_hard(net,self.ds.high),0.)

    def test_time_weighted_gate_is_shared_by_fit_and_sampler(self):
        s = torch.tensor([[1.,.4,.2]],dtype=torch.double)
        torch.testing.assert_close(draw.timed_weights(s,s.new_zeros(1,1)),s.softmax(1))
        torch.testing.assert_close(draw.timed_weights(s,s.new_full((1,1),.99)),
                                   scores(s,'quadratic').softmax(1))
        trained = []
        def fit(net,adapter,x,clock,cfg,routing):
            t = x.new_full((len(x),1),.72)
            h = net.autoencoder.encode(.72*x,t)+adapter(.72*x,t)
            p = routing(h,t,None,None)
            p[:,0].sum().backward()
            self.assertGreater(float(adapter.net[-1].weight.grad.norm()),0)
            trained.append(p.detach())
        with patch.object(draw.noise,'local_time',return_value=.3),patch.object(draw.noise,'fit',fit):
            net = draw.calibrated(self.ds,self.ck,self.start,self.clean,452001,11,'cpu',timed=True)
        x = self.ds.high
        _,gate = draw.phase2.sampling_prediction(net,.72*x,x.new_full((len(x),1),.72),.3)
        torch.testing.assert_close(gate,trained[0])
        self.assertEqual(draw.verify_timed(net,x),0.)
        self.assertEqual(draw.verify_hard(net,x),0.)

    def test_soft_decomposition_includes_cross_term(self):
        s = torch.tensor([[1.,.5]],dtype=torch.double)
        x = s.new_zeros(1,1)
        y = s.new_tensor([[[1.],[-2.]]])
        for arm in ('raw','linear','quadratic'):
            r = accounting(s,y,x,1.,arm)
            self.assertEqual(r['overlap'],0)
            self.assertLess(r['cross'],0)
            self.assertEqual(r['restricted'],1.)
            self.assertAlmostEqual(r['soft']**2,r['inside']**2+r['outside']**2+r['cross'])

    def test_reject_different_training_pool_or_encoder(self):
        self.ck['meta']['observations'] = 'stale'
        with self.assertRaisesRegex(ValueError,'observations'):
            self.calibrated()
        self.ck['meta']['observations'] = draw.digest(self.ds.high)
        with torch.no_grad():
            self.clean.autoencoder.encoder[0].bias.add_(.01)
        with self.assertRaisesRegex(ValueError,'encoder'):
            self.calibrated()

    def test_same_clock_before_split_and_frozen_calibration(self):
        def fit(net,adapter,x,clock,cfg):
            self.assertIs(net,self.clean)
            self.assertTrue(torch.is_grad_enabled())
            self.assertFalse(any(p.requires_grad for p in net.parameters()))
            self.assertEqual((clock,cfg.batch,cfg.steps,cfg.sample_target),(.65,256,5000,False))
            with torch.no_grad():
                adapter.net[-1].bias.fill_(.1)
        with patch.object(draw.noise,'local_time',return_value=.65) as clock, \
             patch.object(draw.noise,'fit',side_effect=fit) as fit_call,torch.no_grad():
            net = self.calibrated()
            fit_call.assert_called_once()
            self.assertIs(clock.call_args.args[0],self.start)
            self.assertLess(draw.verify_soft(net,self.ds.high),1.e-5)
            self.assertLess(draw.verify_hard(net,self.ds.high),1.e-5)

    def test_draws_match_existing_initial_noise_and_native_scoring(self):
        base = SimpleNamespace(dataset=lambda _:self.ds,initial=lambda *args:self.start,
                               global_ck=lambda *args:self.ck)
        train = SimpleNamespace(model=lambda *args:self.clean)
        def sample(net,ds,initial_noise,num_samples,steps,t_speciation,hard):
            self.assertEqual((num_samples,steps,t_speciation),(5000,100,.65))
            return (ds.high+float(hard),)
        with TemporaryDirectory() as root,patch.object(draw,'OUT',Path(root)), \
             patch.dict(sys.modules,chord_base=base,chord_train=train), \
             patch.object(draw.noise,'local_time',return_value=.65),patch.object(draw.noise,'fit'), \
             patch.object(draw.phase2,'sample',side_effect=sample):
            draw.run('new','source',452001,11,'residual','cpu')
            result = rows(Path(root)/'new/452001_11_residual_samples.csv')
            self.assertEqual(len(result),6)
            # CPU normal draws may vary across PyTorch builds. Recreate the reference
            # stream with the same build as the sampler and the published seed tuple.
            expected = {d:draw.digest(torch.randn((5000,64),generator=torch.Generator().manual_seed(d)))
                        for d in (20261129,9571,9572)}
            self.assertEqual({(int(r['draw']),r['mode']) for r in result},
                             {(d,m) for d in expected for m in ('soft','hard')})
            for r in result:
                self.assertEqual(r['initial'],expected[int(r['draw'])])
                self.assertAlmostEqual(float(r['w1']),3**.5 if r['mode']=='hard' else 0.,places=6)
            with self.assertRaises(FileExistsError):
                draw.run('new','source',452001,11,'residual','cpu')
