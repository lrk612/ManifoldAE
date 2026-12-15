"""CPU checks for held-out endpoints, model reuse and paired timed sampling."""
from contextlib import ExitStack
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
    import island_draw as island
    from pilot import MoE_BottleneckNet
    from report import rows


class TestIslandDraw(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        x = torch.randn(18,64)
        self.ds = SimpleNamespace(high=x,low=x[:,:3],project_down=lambda y:y[:,:3])
        self.base = MoE_BottleneckNet(64,intrinsic_dim=2,n_experts=2).eval()
        self.models = {arm:deepcopy(self.base) for arm in island.ARMS}
        self.split = True
        fit = SimpleNamespace(model=lambda root,d,s,m,a,device:self.models[a],
                              triggered=lambda *args:self.split)
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(sys.modules,island_fit=fit))
        stack.enter_context(patch.object(island,'dataset',return_value=self.ds))
        self.out = Path(stack.enter_context(TemporaryDirectory()))
        stack.enter_context(patch.object(island,'OUT',self.out))

    def test_complete_holdout_matches_direct_decoding(self):
        tracks = torch.randn(2,259,64)
        with patch.object(island,'heldout',return_value=tracks) as heldout:
            island.run('rec',452001,11,mode='clean')
            heldout.assert_called_once_with(self.ds,451178)
        records = rows(self.out/'rec/452001_11_clean_reconstruction.csv')
        x = tracks.flatten(0,1).double()
        train = self.ds.high
        radius = (train-train.mean(0)).square().sum(1).mean().sqrt()
        self.assertEqual(len(records),8)
        for r in records:
            self.assertEqual((r['reuse'],r['triggered']),('','1'))
            self.assertEqual((r['observations'],r['n'],r['test_seed']),(draw.digest(x),'518','451178'))
            net = self.models[r['arm']]
            h = island.encode(net,x)
            f,g = net.moe.expert_outputs(h)
            y = net.autoencoder.decode(f.flatten(0,1)).unflatten(0,g.shape)
            if r['policy']=='timed':
                g = draw.timed_weights(net.moe.gate(h),x.new_full((len(x),1),.99))
            for mode,pred in [('soft',(g[:,:,None]*y).sum(1)),('hard',y[torch.arange(len(x)),g.argmax(1)])]:
                expected = (pred-x).square().sum(1).mean().sqrt()/radius
                self.assertAlmostEqual(float(r[mode]),expected.item(),places=11)

    def test_reuse_requires_identical_weights(self):
        self.split = False
        with torch.no_grad():
            next(self.models['axis'].parameters()).add_(.02)
        with patch.object(island,'heldout',return_value=torch.randn(2,6,64)):
            with self.assertRaises(AssertionError):
                island.run('rec',452001,11)
        with self.assertRaisesRegex(ValueError,'diffusion'):
            island.run('bad',452001,11,mode='clean',generate=True)

    def test_timed_generation_shares_reference_clock_dispatch_and_draws(self):
        self.split = False
        ck = dict(model=self.base.autoencoder.state_dict(),
                  meta=dict(data_seed=452001,seed=11,mode='diffusion',observations=draw.digest(self.ds.high)))
        def sample(net,ds,initial_noise,num_samples,steps,t_speciation,hard):
            self.assertIsInstance(net,draw.TimedDenoiser)
            self.assertEqual((num_samples,steps,t_speciation),(5000,100,.61))
            return (ds.high+float(hard),)
        with patch.object(island,'global_ck',return_value=ck) as load, \
             patch.object(island,'initial',return_value=self.base), \
             patch.object(draw.noise,'local_time',return_value=.61),patch.object(draw.noise,'fit') as fit, \
             patch.object(draw.phase2,'sample',side_effect=sample) as sample_call:
            island.run('gen',452001,11,generate=True,device='cpu')
            load.assert_called_once_with('chordFit',452001,11,'diffusion')
            self.assertIsNotNone(fit.call_args.kwargs['routing'])
            self.assertEqual((fit.call_count,sample_call.call_count),(1,6))
            with self.assertRaises(FileExistsError):
                island.run('gen',452001,11,generate=True,device='cpu')
        data = rows(self.out/'gen/452001_11_samples.csv')
        self.assertEqual(len(data),24)
        self.assertEqual({(r['arm'],int(r['draw']),r['mode']) for r in data},
                         {(a,d,m) for a in island.ARMS for d in draw.DRAWS for m in ('soft','hard')})
        for r in data:
            self.assertEqual(r['reuse'],'' if r['arm']=='quarter' else 'quarter')
            self.assertEqual((r['policy'],float(r['soft_delta']),float(r['hard_delta'])),('timed',0.,0.))
            self.assertAlmostEqual(float(r['w1']),3**.5 if r['mode']=='hard' else 0.,places=6)
