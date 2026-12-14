"""Status swaps must remain visible even when aggregate errors match."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import trust_audit as audit
    from report import rows


def model(index):
    def gate(h):
        return torch.cat([torch.zeros_like(h),torch.full_like(h,-.5)],1)

    def expert(h):
        return h+(h.round()==index),h

    ae = SimpleNamespace(encode=lambda x,t:x/t,decode=lambda z:z)
    return SimpleNamespace(autoencoder=ae,moe=SimpleNamespace(gate=gate,experts=[expert]*2))


class TrustAudit(unittest.TestCase):
    def setUp(self):
        self.x = torch.arange(4,dtype=torch.double)[:,None]
        self.bank = dict(base=model(1),safe=model(2))

    def test_swaps(self):
        a,b = audit.chart(self.x,self.x,0,self.bank,.0625)
        self.assertEqual((a['lost'],a['rescued']),(0,0))
        self.assertEqual([b[f] for f in ('point_before','point_after','point_lost','point_rescued')],
                         [1,1,1,1])
        self.assertEqual([b[f] for f in ('pairs','before','after','lost','rescued')],[6,2,2,1,1])
        self.assertAlmostEqual(b['rms'],.03125)
        self.assertAlmostEqual(b['drift'],.0625/2**.5)
        y = self.x[1:2]
        a,_ = audit.chart(y,y,0,self.bank,.05)
        self.assertEqual((a['point_before'],a['pairs']),(0,0))

    def test_changed_logit_in_last_batch_without_domain_change(self):
        net = self.bank['safe']
        gate = net.moe.gate
        net.moe.gate = lambda h: gate(h)-(h>511.5)*.25
        with self.assertRaisesRegex(ValueError,'safe'):
            audit.fixed_support(self.bank,torch.arange(513,dtype=torch.double)[:,None])

    def replay(self,train):
        cfg = SimpleNamespace(sample=False,train=train,original='prior' if train else None)
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            setup = (folder,self.bank,self.x,.0625,None,None)
            paths = [v[None] for v in self.x.chunk(2)]
            test = [(key,self.x[None]) for key in ('standard','bursts','val_bursts')]
            with patch.object(audit,'setup',return_value=setup), \
                 patch.object(audit,'tracks',return_value=[('train',paths)]), \
                 patch.object(audit,'splits',return_value=test), \
                 patch.object(audit,'load',return_value=dict(inner=model(1),guided=model(2))):
                if train:
                    with self.assertRaises(ArithmeticError):
                        audit.run(cfg)
                else:
                    audit.run(cfg)
            return rows(folder/'audit.csv')

    def test_training_failure_saves_controls_cross_track_pairs_and_empty_charts(self):
        result = self.replay(True)
        self.assertEqual(len(result),8)
        self.assertEqual({r['tag'] for r in result},{'base','inner','guided','safe'})
        for r in result:
            self.assertEqual((r['points'],r['pairs']),('4','6') if r['expert']=='0' else ('0','0'))

    def test_heldout_records_losses_without_rejecting(self):
        result = self.replay(False)
        self.assertEqual({r['split'] for r in result},{'standard','bursts','val_bursts'})
        self.assertEqual(sum(int(r['lost']) for r in result),3)


if __name__=='__main__':
    unittest.main()
