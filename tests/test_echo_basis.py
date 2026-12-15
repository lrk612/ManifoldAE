"""Check native projection, time-series generator pairing and training audit invariants."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import sys
import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import echo_basis as eb
    import echo_report
    from report import rows


class EchoTransferTest(TestCase):
    def test_restore_orthogonality_without_rotating_or_rescaling_inputs(self):
        x = torch.empty(12,68)
        v = torch.eye(68,64)
        v[3,2] = 3.e-5
        v[20,20] = -1.0001
        with patch.object(torch,'pca_lowrank',return_value=(None,None,v)):
            q = eb.basis(x)
        torch.testing.assert_close(q.T@q,torch.eye(64),atol=1.e-6,rtol=1.e-6)
        torch.testing.assert_close(q@q.T@v,v)
        self.assertTrue(((q*v).sum(0)>0).all())

    def test_calibrated_is_a_native_backbone(self):
        from collections import defaultdict
        data = defaultdict(list)
        for name in ('ks','lo','cylinder','fhn_stable'):
            d = 2 if name=='ks' else 1
            r = dict(name=name,d=d,k=2*d,soft_nrmse=.1,hard_nrmse=.2,soft_w1=.1,hard_w1=.2)
            for arm in ('v7','metric','calibrated'):
                data['fields'].append(dict(r,arm=arm))
            for k in (2*d,4*d):
                data['basis'].extend([dict(r,k=k,phase='diffusion',soft_nrmse=.05)]*3)
        echo_report.joint_scores(data)
        g = data['field_comparison']
        self.assertEqual(len(g),32)
        self.assertTrue(all(v['models']==1 and v['rec_drop']==0 for v in g if v['arm']=='calibrated'))
        self.assertTrue(all(v['rec_drop']==50 for v in g if v['arm']=='2d' and v['mode']=='soft'))
        for mode in ('soft','hard'):
            for i in range(6):
                data['comparison'].append(dict(mode=mode,name=str(i),arm='tempered',rec_drop=80.,w1_drop=30.))
        echo_report.pooled(data)
        s, = [v for v in data['pooled'] if v['group']=='combined' and v['mode']=='soft' and v['arm']=='2d']
        self.assertEqual((s['systems'],s['rec_drop'],s['w1_drop'],s['mean_drop']),(10,68.,18.,43.))

    def test_native_pairing_and_budget(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            x = torch.randn(75,64)
            parent = folder/'pilot/ks_11_diffusion'
            trial = SimpleNamespace(meta=dict(name='ks',seed=11,mode='diffusion',steps=100000,
                                    initial='initial',rng='rng',observations=eb.digest(x)))
            def fake_train(*args):
                return None,torch.nn.Linear(2,2),dict(steps=0)
            mock_adapter = SimpleNamespace(adapter=torch.nn.Linear(2,2))
            sampler = SimpleNamespace(atlas=SimpleNamespace(autoencoder=mock_adapter),switch_time=.4)
            with patch.multiple(eb,OUT=folder,fields=lambda *a:(x,x,.8,None,None),
                                neighborhood=lambda *a:(40,),pretrain=lambda *a,**kw:parent.mkdir(parents=True),
                                load=lambda *a:vars(trial),calibrate=lambda *a:sampler,
                                fit=lambda *a:(torch.eye(64),1.,1.),train=fake_train,
                                score=lambda *a:({'frames':len(x)},[dict(draw=i,steps=100) for i in eb.DRAWS]),
                                save_state=lambda *a:None):
                eb.run('pilot','ks',11,'diffusion',folder,'cpu')
                with self.assertRaises(FileExistsError):
                    eb.run('pilot','ks',11,'diffusion',folder,'cpu')
                with self.assertRaises(ValueError):
                    eb.run('pilot','ks',11,'diffusion',folder,'cpu',resume_first=True)
            g = rows(parent/'samples.csv')
            self.assertEqual(len(g),6)
            self.assertEqual({(r['train_steps'],r['steps']) for r in g},{('100000','100')})
            self.assertEqual([r['k'] for r in rows(parent/'scores.csv')],['4','8'])
