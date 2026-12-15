"""Test the frozen field comparison on synthetic fields, without an archive."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import echo_field as field
    import echo_gate


class TestEchoField(unittest.TestCase):
    def test_periodic_split_and_target(self):
        raw = torch.arange(5632.).reshape(-1,1)
        with patch.object(field.pde,'_read',return_value=raw) as read:
            ds = field.periodic(Path('raw'))
        read.assert_called_once_with(Path('raw/fhn_periodic.npy'),(5632,2,128,128))
        torch.testing.assert_close(ds['diffusion_train'],raw[:4096])
        test = ds['test'][0]
        torch.testing.assert_close(test,raw[4608:])
        expected = field.even(test,field.SAMPLES)
        torch.testing.assert_close(field.target_frames('fhn_stable',test),expected)
        self.assertFalse(torch.equal(field.even(field.even(test,1000),field.SAMPLES),expected))

    @torch.no_grad()
    def test_block_metric_and_dispatch(self):
        torch.manual_seed(17)
        shape = (2,16,16)
        net = field.SpatialMoEBottleneckNet(shape).double().eval()
        x = torch.randn(33,512,dtype=torch.double)
        expected,_,_ = echo_gate.fit(net,x)
        adapter = field.FieldCorrection(torch.eye(512,3),torch.ones(3)).double()
        adapter.correction.net[-1].bias.fill_(.2)
        net.autoencoder = field.Corrected(net,adapter)
        w = field.fit(net,x,batch=7)
        torch.testing.assert_close(w,expected,rtol=1.e-6,atol=1.e-7)
        router = field.Router(net,w)
        field.verify(router,x,.1,w)
        t = x.new_full((len(x),1),.99)
        h = field.encode(net.autoencoder,x)
        p = router.endpoint().moe.gate(h).softmax(1)
        torch.testing.assert_close(p,router(t*x,t)[1].squeeze(-1))
        # The adapter must affect the input h but not the clean re-encoding.
        t.fill_(.8)
        h = net.autoencoder.encode(x,t)
        y,s = router.policy(h,t)
        dh = torch.stack([field.encode(net.autoencoder.backbone,v)-h for v in y.unbind(1)],1)
        cost = field.penalty((dh@w).norm(dim=-1))
        torch.testing.assert_close(s,net.moe.gate(h)-field.temper(cost,t))

    @torch.no_grad()
    def test_same_noise_three_arms_and_protection(self):
        torch.manual_seed(7)
        raw = torch.randn(4096,64)
        center = raw.mean(0)
        scale = (raw-center).square().mean().sqrt()
        seq = torch.randn(1,1313,64)
        base = field.MoE_BottleneckNet(64)
        adapter = field.FieldCorrection(torch.eye(64,4),torch.ones(4))
        files = {'normalization.pth':dict(center=center,scale=scale),
                 'seed1/model.pth':base.autoencoder.state_dict(),
                 'MoE/model.pth':base.state_dict(),
                 'ks_refined.pth':dict(name='ks',model=base.state_dict(),
                                       args=dict(beta=18.,local_beta=12.)),
                 'ks_adapter.pth':dict(source='matched',ts=.35,adapter=adapter.state_dict())}

        def load(path):
            key = path.parent.name+'/model.pth' if path.name=='model.pth' else path.name
            return files[key]

        def data(name):
            return dict(diffusion_train=raw,field_shape=(1,64),train=raw[:3939].unsqueeze(0),
                        evaluation_scale=scale,test=seq)

        rows = {}
        old = field.pde.RAW
        with TemporaryDirectory() as tmp, patch.object(field,'OUT',Path(tmp)), \
                patch.object(field.pde,'load_data',data),patch.object(field,'load',load), \
                patch.object(field,'SAMPLES',8),patch.object(field,'table',lambda p,r:rows.update({p.name:r})):
            field.run('trial','ks',Path(tmp),'cpu')
            saved = Path(tmp)/'trial/ks/scores.csv'
            saved.touch()
            with self.assertRaises(FileExistsError):
                field.run('trial','ks',Path(tmp),'cpu')
            with self.assertRaisesRegex(ValueError,'adapter source'):
                files['ks_adapter.pth']['source'] = 'wrong'
                field.checkpoints('ks',(1,64),Path(tmp)/'seed1',raw)
            files['normalization.pth']['center'] = center+1
            with self.assertRaisesRegex(ValueError,'Training fields'):
                field.fields('ks',Path(tmp),'cpu')
        self.assertEqual(field.pde.RAW,old)
        scores,samples = rows['scores.csv'],rows['samples.csv']
        self.assertEqual([r['arm'] for r in scores],['v7','calibrated','metric'])
        self.assertEqual({r['frames'] for r in scores},{1313})
        self.assertEqual({r['n_test'] for r in scores},{1000})
        self.assertEqual(len(samples),18)
        self.assertEqual(len({r['target'] for r in samples}),1)
        self.assertEqual(len({r['initial'] for r in samples}),3)
        for draw in field.DRAWS:
            batch = [r for r in samples if r['draw']==draw]
            self.assertEqual(len(batch),6)
            self.assertEqual(len({r['initial'] for r in batch}),1)
            self.assertEqual({r['readout'] for r in batch},{'soft','hard'})
