"""Sampling and job manifest checks independent of the large archives."""
from pathlib import Path
import sys
from unittest.mock import patch
import unittest

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import span_report as report
    import span_run as run
    import span_inverse as inverse
    from span_field import MoE_BottleneckNet


class SpanReportTest(unittest.TestCase):
    def test_unique_targets(self):
        plan = [(tag,run.stem(job)) for tag in run.TAGS for job in run.jobs(tag,'archive')]
        self.assertEqual(len(plan),156)
        self.assertEqual(len(set(plan)),len(plan))
        for tag,path in plan:
            if tag=='spanOnly':
                self.assertIn(('spanControl',path),plan)
            if tag=='spanApply':
                self.assertIn(('spanTransfer',path),plan)
            if tag=='spanSample':
                prefix,update = path.rsplit('_',1)
                self.assertIn(('spanHead',prefix),plan)
                if update!='head':
                    self.assertIn(('spanInverse',path),plan)

    def test_readout_and_pairing(self):
        ref = report.archive('samples',name='lorenz',arm='tempered',data_seed='1',seed='11')
        report.paired(ref,ref)
        for key in ('steps','initial','draw','switch','hard_delta','soft_delta'):
            altered = [dict(ref[0],**{key:'999'}),*ref[1:]]
            with self.assertRaises(ValueError):
                report.paired(altered,ref)
        with self.assertRaises(ValueError):
            report.paired(ref[:5],ref)

    def test_inverse_support(self):
        with torch.random.fork_rng():
            torch.manual_seed(78)
            net = MoE_BottleneckNet(64,intrinsic_dim=2,n_experts=2).double().eval()
            x = torch.randn(48,64,dtype=torch.double)
            with torch.no_grad():
                net.requires_grad_(False)
                new,records = inverse.adjust(net,x,[0],'anchor')
            row, = records
            self.assertGreater(row['points'],0)
            self.assertLess(row['rms1'],row['rms0'])
            keys = [k for k,v in new.state_dict().items() if not v.equal(net.state_dict()[k])]
            self.assertTrue(keys and all(k.startswith('moe.experts.0.decoder.') for k in keys))
