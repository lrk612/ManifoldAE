"""CPU checks for the WEAVE gate in both adapter calibration and sampling."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import weave_draw as draw
    from weave_fit import Gate
    from echo_time import dispatch as metric
    from learn import experts
    from pilot import MoE_BottleneckNet,smooth


class TestWeaveDraw(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(51)
        self.x = torch.randn(17,64)
        self.start = smooth(MoE_BottleneckNet(64,n_experts=3),18.).eval().requires_grad_(False)
        self.clean = deepcopy(self.start)
        self.clean.moe.gate.expert_embeddings.zero_()
        self.w = torch.randn(64,64)*.012
        self.theta = self.x.new_tensor([1.4,.7,.35])
        self.ck = dict(model=self.start.autoencoder.state_dict(),meta=dict(observations=draw.digest(self.x)))
        self.ds = SimpleNamespace(high=self.x,low=self.x[:,:2],project_down=lambda x:x[:,:2])

    def fit(self,model,adapter,x,clock,cfg,routing):
        with torch.no_grad():
            adapter.net[-1].bias.fill_(.04)
        t = x.new_full((len(x),1),.98)
        h = model.autoencoder.encode(t*x,t)+adapter(t*x,t)
        f,_ = experts(model.moe,h)
        y = model.autoencoder.decode(f.flatten(0,1)).view_as(f)
        g = routing(h,t,y,model.moe.gate(h).softmax(1))
        g[:,0].sum().backward()
        grad = adapter.net[-1].weight.grad
        self.assertTrue(torch.isfinite(grad).all() and float(grad.norm())>0)
        self.trained = g.detach()

    def calibrated(self):
        with patch.object(draw.noise,'fit',self.fit),patch.object(draw.noise,'local_time',return_value=.6):
            return draw.calibrate(self.ds,self.start,self.clean,self.ck,self.w,self.theta,11,'cpu')

    def test_adapter_and_clean_dispatch(self):
        net = self.calibrated()
        x,self_gate = self.x,Gate(self.clean,self.w,self.w.new_tensor(1.),self.theta)
        for time in (.98,.99):
            t = x.new_full((len(x),1),time)
            h = net.atlas.autoencoder.encode(t*x,t)
            f,_ = self.clean.moe.expert_outputs(h)
            y = self.clean.autoencoder.decode(f.flatten(0,1)).view_as(f)
            s = draw.dispatch(net.atlas,h,t,y,self.w,self.theta)
            if time==.99:
                self.assertTrue(torch.equal(s,self_gate(h)))
            else:
                self.assertFalse(torch.equal(s,self_gate(h)))
                _,g = draw.phase2.sampling_prediction(net,t*x,t,net.switch_time)
                torch.testing.assert_close(g,self.trained)
            # The unit policy is the exact archived tempered metric gate.
            baseline = draw.dispatch(net.atlas,h,t,y,self.w,x.new_tensor([1.,0.,1.]))
            self.assertTrue(torch.equal(baseline,metric(net.atlas,h,t,y,self.w)))

    def test_independent_predictions(self):
        net,x = self.calibrated().double(),self.x.double()
        with patch.object(draw.phase2,'sampling_prediction',wraps=draw.phase2.sampling_prediction) as calls:
            checks = draw.verify(net,x)
            self.assertEqual(calls.call_count,6)
            self.assertLess(max(checks.values()),1.e-9)
        # Clean scores still agree when tempering is broken, so the midpoint must catch it.
        with patch.object(draw,'temper',side_effect=lambda p,t:p),self.assertRaises(AssertionError):
            draw.verify(net,x)
        with patch.object(draw,'timed_weights',side_effect=lambda s,t:s.softmax(1)),self.assertRaises(AssertionError):
            draw.verify(net,x)

    def test_paired_draws_and_immutable_metadata(self):
        prepared = self.ds,self.clean,self.w.double(),None,None,{'full':self.theta.double()}
        def sample(net,ds,initial_noise,num_samples,steps,t_speciation,hard):
            self.assertEqual((num_samples,steps,t_speciation),(17,100,.6))
            return (initial_noise,)
        with patch.object(Path,'mkdir'),patch.object(draw,'prepare',return_value=prepared),\
             patch.object(draw,'model',return_value=self.start),patch.object(draw,'checkpoint',return_value=self.ck),\
             patch.object(draw.noise,'fit',self.fit),patch.object(draw.noise,'local_time',return_value=.6),\
             patch.object(draw,'SAMPLES',17),patch.object(draw.phase2,'sample',side_effect=sample),\
             patch.object(draw,'wasserstein_distance',return_value=.3),patch.object(draw,'table') as output:
            draw.run('weaveDraw','circle',1,11,'diffusion',2,'full','cpu')
        path,rows = output.call_args.args
        self.assertEqual(path.parent.name,'circle_1_11_diffusion_2_full')
        self.assertEqual(len(rows),6)
        self.assertEqual({r['theta'] for r in rows},{draw.digest(prepared[-1]['full'])})
        self.assertEqual({r['weight'] for r in rows},{draw.digest(prepared[2])})
        self.assertEqual(len({r['initial'] for r in rows}),3)
        for seed in draw.DRAWS:
            pair = [r for r in rows if r['draw']==seed]
            self.assertEqual({r['mode'] for r in pair},{'soft','hard'})
            self.assertEqual(pair[0]['initial'],pair[1]['initial'])


if __name__=='__main__':
    unittest.main()
