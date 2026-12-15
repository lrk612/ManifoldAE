"""Compare PDE reconstruction and paired noise to the original K=2d protocol."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import weave_field as wf

eb = wf.eb


class TestWeaveField(unittest.TestCase):
    def test_metric_matches_original(self):
        torch.manual_seed(1)
        x,seq = torch.randn(80,64),torch.randn(1025,96)
        p = torch.linalg.qr(torch.randn(96,64)).Q
        net = eb.smooth(eb.MoE_BottleneckNet(64,intrinsic_dim=1,n_experts=2),18.).eval()
        w = torch.randn(64,64)*.012
        old,_ = eb.score('fhn_stable','clean',11,96,x,seq,.84,p,net,w,None)
        new,owner = wf.score(net,seq,p,.84,w,torch.tensor([1.,0.,1.]))
        self.assertEqual(len(owner),len(seq))
        for k in set(old)-{'trajectory','retained'}:
            self.assertAlmostEqual(old[k],new[k],places=6,msg=k)
        self.assertEqual(new['fail']+new['both_ok'],new['switches'])

    def test_off_span_error_and_candidate_overlap(self):
        # All projected predictions are zero, but the omitted channel is visible in the field.
        seq = torch.zeros(4,65)
        seq[2,-1] = 1.
        y = torch.zeros(4,2,64)
        proj = torch.eye(65,64)
        s = torch.tensor([[0.,-.5],[0.,-.1],[-.1,0.],[-.2,0.]])
        c = (64/65)**.5
        err = wf.native(y,seq,proj,c,2.)
        self.assertAlmostEqual(float(err[2,0]),2./65**.5,places=6)
        row,_ = wf.diagnostics(s,err,y,proj,c,2.)
        for key,value in dict(switches=1,inside=1,fail=1,both_ok=0,covered=3,
                              unavailable=1,overlap=3,double_ok=2,points=7).items():
            self.assertEqual(row[key],value,key)

    def test_periodic_frames_and_raw_noise_pairing(self):
        seq = torch.arange(1024.).view(-1,1).expand(-1,64)
        truth = eb.even(seq,eb.SAMPLES)
        self.assertFalse(torch.equal(truth,eb.even(eb.even(seq,1000),eb.SAMPLES)))
        old = {}
        for i in eb.DRAWS:
            h = eb.digest(torch.randn(eb.SAMPLES,64,generator=torch.Generator().manual_seed(i)))
            for m in ('soft','hard'):
                old[i,m] = dict(draw=str(i),n='192',steps='100',n_truth='192',
                                target=eb.digest(truth),initial=h,noise64=h)
        def generate():
            return list(wf.generate('fhn_stable',seq,torch.eye(64),2.,wf.SimpleNamespace(switch_time=.4),old))
        with patch.object(eb,'sample',side_effect=lambda net,z,t,hard:(z,None)),\
             patch.object(eb,'generation_distance',return_value=.25):
            results = generate()
            self.assertEqual(len(results),6)
            self.assertTrue(all(r['w1']==.5 for r in results))
            old[eb.DRAWS[0],'hard']['noise64'] = 'wrong'
            with self.assertRaises(ValueError):
                generate()

    def test_reference_isolation(self):
        rows = wf.rows
        def read(path):
            file = 'echo_basis_draws' if path.name in ('samples.csv','echo_basis_draws.csv') else 'echo_basis'
            return rows(ATLAS/'results'/(file+'.csv'))
        with patch.object(wf,'rows',side_effect=read):
            for name in eb.NAMES:
                for mode in ('clean','diffusion'):
                    r,d = wf.reference(Path('source'),name,11,mode,2*eb.DIM[name])
                    self.assertEqual(len(d),6 if mode=='diffusion' else 0)
                    self.assertEqual(int(r['k']),2*eb.DIM[name])
        with self.assertRaises(ValueError):
            wf.run('echoBasis','ks',11,'clean',Path('.'),'cpu')


if __name__=='__main__':
    unittest.main()
