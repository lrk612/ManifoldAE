"""CPU checks for native KS splits, calibration and paired inference."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import join_ks as ks
    import join_ks_eval as evaluate
    import join_sample as sampling
    import noise
    from pilot import MoE_BottleneckNet


class JoinKS(unittest.TestCase):
    def test_only_training_pool_sets_normalization(self):
        center = torch.arange(64).float()
        fields = torch.stack((center-2,center+2))
        raw = dict(diffusion_train=fields,train=fields[:1],val=fields*100,test=-fields)
        with patch.object(ks,'dataset',return_value=raw):
            x,mu,s = ks.inputs('data')
            raw['test'].fill_(float('nan'))
            raw['val'].zero_()
            torch.testing.assert_close(ks.inputs('data'),(x,mu,s))
        torch.testing.assert_close(mu,center)
        self.assertEqual(s.item(),2.)
        torch.testing.assert_close(x,(fields-center)/2)

    def test_pde_scale_and_nested_test_subset(self):
        train = torch.arange(3939.).square().view(1,-1,1).expand(-1,-1,64)
        test = torch.arange(1313.).view(1,-1,1).expand(-1,-1,64)
        data = dict(train=train,test=test,diffusion_train=torch.zeros(4096,64))
        seq,subset,truth,factor = evaluate.fields(data,torch.arange(64.),torch.tensor(3.))
        torch.testing.assert_close(seq,(test[0]-torch.arange(64.))/3)
        torch.testing.assert_close(subset,seq[torch.linspace(0,1312,1000).long()])
        torch.testing.assert_close(truth,subset[torch.linspace(0,999,192).long()])
        self.assertFalse(torch.equal(truth,seq[torch.linspace(0,1312,192).long()]))
        ref = train[0,torch.linspace(0,3938,2048).long()]
        self.assertEqual(factor,3./(ref-ref.mean(0)).square().mean().sqrt().item())
        with self.assertRaises(ValueError):
            evaluate.fields(dict(data,test=test[:,:1000]),torch.zeros(64),torch.tensor(1.))

    def test_saved_models_reject_changed_training_fields_or_route(self):
        x,mu,s = torch.randn(8,64),torch.zeros(64),torch.tensor(1.)
        model = MoE_BottleneckNet(64,intrinsic_dim=ks.D,n_experts=4*ks.D).state_dict()
        start = dict(model=model,args=dict(beta=18.,local_beta=6.),center=mu,scale=s)
        updated = deepcopy(model)
        saved = {'start.pth':start,'ks.pth':dict(meta=dict(observations=ks.digest(x))),
                 'difference.pth':dict(model=updated)}
        def load():
            return list(ks.models('base','data',11,'clean','cpu',extra='other'))
        with patch.object(ks,'inputs',return_value=(x,mu,s)), \
             patch.object(ks,'read',side_effect=lambda path:saved[path.name]):
            updated['autoencoder.decoder.0.bias'].add_(.1)
            self.assertEqual([r[0] for r in load()],['start','difference'])
            for key in ('moe.gate.expert_embeddings','autoencoder.time_embed.0.bias'):
                updated[key] = model[key]+.1
                with self.assertRaisesRegex(ValueError,key):
                    load()
                updated[key] = model[key]
            x[0,0] += .1
            with self.assertRaisesRegex(ValueError,'data do not match'):
                load()


class JoinInference(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(15)
            self.x = torch.randn(16,64)
            self.clean = MoE_BottleneckNet(64,intrinsic_dim=2,n_experts=4).eval().requires_grad_(False)
            adapter = noise.NoiseEncoder(64).requires_grad_(False)
            adapter.net[-1].bias.fill_(.25)
            late = noise.attach(deepcopy(self.clean),adapter.state_dict(),'cpu')
            late.switch_time = .65
            self.net = ks.SplitDenoiser(ks.BottleneckNet(64),late).eval().requires_grad_(False)

    def test_clean_endpoint_and_actual_dispatch(self):
        x,clean,net = self.x,self.clean,self.net
        clean.autoencoder.decoder[-1].bias.add_(.125)
        clean.moe.experts[0].decoder[-1].bias.add_(.25)
        sampling.install(net,clean)
        sampling.check_endpoint(net,clean,x)
        t = x.new_full((len(x),1),.82)
        shift = net.atlas.autoencoder.encode(t*x,t)-clean.autoencoder.encode(t*x,t)
        torch.testing.assert_close(shift,torch.full_like(x,.25*(.99-.82)))
        for model in (clean,net):
            errors = evaluate.verify(model,clean,x,net.switch_time)
            self.assertLess(max(errors.values()),1.e-6)
        self.assertLess(sampling.verify_soft(net,x),1.e-6)
        self.assertLess(sampling.verify_hard(net,x),1.e-6)
        net.atlas.autoencoder.backbone.encoder[-1].bias.add_(.125)
        with self.assertRaisesRegex(ValueError,'changed clean coordinates'):
            sampling.check_endpoint(net,clean,x)

    def test_install_rejects_gate_or_time_embedding_change(self):
        for part in (self.clean.moe.gate,self.clean.autoencoder.time_embed):
            p = next(part.parameters())
            original = p.clone()
            p.add_(.1)
            with self.assertRaises(AssertionError):
                sampling.install(self.net,self.clean)
            p.copy_(original)

    def test_dispatch_check_rejects_substituting_the_other_readout(self):
        original = self.net.forward
        for wrong_mode in (True,False):
            def wrong(x,t,hard=False):
                return original(x,t,hard=wrong_mode)
            with patch.object(self.net,'forward',side_effect=wrong):
                with self.assertRaises(AssertionError):
                    evaluate.verify(self.net,self.clean,self.x,self.net.switch_time)

    def test_zero_switches_keep_frame_error_and_no_seam_quantiles(self):
        self.clean.moe.gate.expert_embeddings.zero_()
        stats,edges = evaluate.seams(self.clean,self.x,2.,11,'start',None)
        self.assertEqual(edges,[])
        self.assertEqual((stats['active'],stats['switches'],stats['valid']),(1,0,0))
        self.assertEqual(stats['radius'],4.)
        for key in ('c1_p95','gap_max','velocity_gap_p95'):
            self.assertNotIn(key,stats)
        hard = evaluate.reconstruct(self.clean,self.x,True)
        self.assertAlmostEqual(stats['hard'],2*(hard-self.x).square().mean().sqrt().item(),places=5)
        with self.assertRaisesRegex(ValueError,'Switch count'):
            evaluate.seams(self.clean,self.x,2.,11,'dual',[{}])


if __name__=='__main__':
    unittest.main()
