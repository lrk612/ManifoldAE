"""Check paired pretraining, frozen probes and teacher targets on CPU."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import learn
    from origin_charts import initialize
    from origin_distill import response
    from origin_fit import BottleneckNet,batch_loss


class OriginTrain(unittest.TestCase):
    def test_clean_endpoint_and_diffusion_velocity(self):
        x = torch.tensor([[1.,2.],[2.,-3.]])
        noise = x.flip(1)
        t = torch.tensor([[.25],[.75]])
        def net(y,time):
            return y*.5+time

        clean = (.99*x*.5+.99-x).square().mean()
        for time,eps in ((t,noise),(1-t,-noise)):
            torch.testing.assert_close(batch_loss(net,x,time,eps,'clean'),clean)
            xt = time*x+(1-time)*eps
            # The velocity residual is the x-prediction residual divided by 1-t.
            loss = ((net(xt,time)-x)/(1-time)).square().mean()
            torch.testing.assert_close(batch_loss(net,x,time,eps,'diffusion'),loss)
        with self.assertRaises(ValueError):
            batch_loss(net,x,t,noise,'unknown')

    def test_reset_pairs_only_the_decoder(self):
        a,b = (BottleneckNet(64).state_dict() for _ in range(2))
        left,right = initialize(a,3,True),initialize(b,3,True)
        transfer = initialize(a,3,False)
        self.assertFalse(torch.equal(left['decoder.0.weight'],a['decoder.0.weight']))
        self.assertFalse(torch.equal(left['decoder.0.weight'],initialize(a,4,True)['decoder.0.weight']))
        for key in a:
            self.assertTrue(torch.equal(transfer[key],a[key]))
            if key.startswith('decoder.'):
                self.assertTrue(torch.equal(left[key],right[key]))
            else:
                self.assertTrue(torch.equal(left[key],a[key]))
                self.assertTrue(torch.equal(right[key],b[key]))

    def test_endpoint_disables_both_noisy_terms_and_freezes_encoder(self):
        x = torch.linspace(-1.,1.,32)[:,None].repeat(1,64)
        initial = BottleneckNet(64).state_dict()
        parts = []
        def one_step(step,*args):
            parts.append(step())

        with TemporaryDirectory() as tmp, patch.object(learn,'OUT',Path(tmp)), \
                patch.object(learn,'prepare',return_value=(None,x,None,.4,None)), \
                patch.object(learn,'optimize',one_step):
            for flag in ([],['--endpoint-only']):
                cfg = learn.arguments(['probe'+str(len(flag)),'circle','--device','cpu',
                                       '--batch','4','--nn','4',*flag])
                learn.train('circle',cfg,initial=initial)
                state = torch.load(Path(tmp)/cfg.tag/'circle.pth',weights_only=True)['model']
                for key,v in initial.items():
                    if not key.startswith('decoder.'):
                        self.assertTrue(torch.equal(v,state['autoencoder.'+key]))
                self.assertFalse(torch.equal(initial['decoder.0.weight'],
                                             state['autoencoder.decoder.0.weight']))
        # The normal training step exercises both expert and shared distillation.
        self.assertTrue((parts[0][[4,7]]>0).all())
        self.assertTrue((parts[1][[4,7]]==0).all())
        self.assertTrue(torch.isfinite(parts[1]).all())

    def test_response_detaches_both_passes(self):
        teacher = BottleneckNet(64)
        x = torch.randn(4,64,requires_grad=True)
        t = x.new_full((len(x),1),.99)
        expected = teacher.encode(.99*teacher(.99*x,t),t)
        target = response(teacher,x)
        torch.testing.assert_close(target,expected)
        self.assertFalse(target.requires_grad)
        self.assertIsNone(target.grad_fn)


if __name__=='__main__':
    unittest.main()
