"""The fitted gate must drive the dense scores and every physical root iteration."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

TESTS = Path(__file__).resolve().parent
ATLAS = TESTS.parent/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),str(TESTS),*sys.path]):
    from test_slope_dense import Short,Base,Gate,Expert
    from echo_probe import account,diagnose
    import slope_dense
    import weave_flow as flow
    from weave_fit import POLICIES, scores


class TestWeaveFlow(unittest.TestCase):
    def setUp(self):
        self.tracks = Short()
        native = self.tracks.grid(16)
        self.data = self.tracks,native,flow.digest(native)
        self.ds = SimpleNamespace(high=self.tracks.original.flatten(0,1))
        self.net = nn.Module()
        self.net.autoencoder = Base()
        self.net.moe = nn.Module()
        self.net.moe.gate = Gate()
        self.net.moe.experts = nn.ModuleList([Expert(v) for v in (1.,1.0015,.9998)])
        self.w = torch.eye(3,dtype=torch.double)
        self.args = self.net,self.ds,self.w,self.w.new_tensor(1.),1.
        self.params = {p:self.w.new_tensor([1.+i*.5,.05*i,1.]) for i,p in enumerate(POLICIES)}
        self.params['wide'] = self.params['relative']*self.w.new_tensor([1.,1.,.5])

    def evaluate(self,device):
        with patch.object(flow,'cached',return_value=self.data) as cached,redirect_stdout(StringIO()):
            summary,examples = flow.evaluate(*self.args,self.params,device)
            cached.assert_called_once_with(self.ds,451199)
        self.assertEqual(len(summary),2*len(POLICIES))
        self.assertTrue(self.net.training and isinstance(self.net.moe.gate,Gate))
        cases = {(v['policy'],v['grid'],v['criterion']):v for v in examples}
        self.assertEqual(len(cases),len(examples))
        for coarse,fine in zip(summary[::2],summary[1::2]):
            for r in (coarse,fine):
                self.assertEqual(r['gate_checked'],2*(17+2))
                self.assertEqual(r['root_checked'],39*(fine['switches']+coarse['compound']))
                self.assertLessEqual(max(r['gate_delta'],r['root_delta']),1.e-8)
                self.assertEqual(r['valid']+r['interrupted'],r['switches'])
                for f in flow.FIELDS:
                    site = r['policy'],r['grid'],f
                    if not r['valid']:
                        self.assertNotIn(site,cases)
                        continue
                    v = cases[site]
                    self.assertEqual((v['third'],v['id'],v[f]),(-1,r[f+'_id'],r[f+'_max']))
                    self.assertLessEqual(v['lo16'],16*v['frame'])
                    self.assertLessEqual(16*v['frame'],v['hi16'])
        return {(r['policy'],r['grid']):r for r in summary}

    def test_metric_and_calibrated_switches(self):
        found = self.evaluate('cpu')
        with patch.object(slope_dense,'cached',return_value=self.data):
            old,_ = slope_dense.evaluate(*self.args,451199,'cpu')
        for row in old:
            current = found['metric',row['grid']]
            for k,v in row.items():
                if k!='arm':
                    self.assertEqual(current[k],v)
        x = self.ds.high
        a,y,_,_,risk = diagnose(self.net,x,self.w,self.args[3],1.)
        for label,t in self.params.items():
            soft,hard = account(x,y,scores(a,risk,t),1.)
            self.assertAlmostEqual(found[label,1]['soft'],soft)
            self.assertAlmostEqual(found[label,1]['hard'],hard)
        self.assertNotEqual(found['metric',16]['root_hash'],found['relative',16]['root_hash'])
        self.assertEqual(found['relative',16]['root_hash'],found['wide',16]['root_hash'])

    def test_gate_disagreement_in_bisection_rejected(self):
        gate = flow.Checked(self.net,self.w,self.args[3],self.params['relative'])
        def prior(h):
            return self.net.moe.gate(h)
        # The score-only path at the root must not fall back to the original gate.
        with patch.object(gate.gate,'forward',side_effect=prior):
            gate(self.ds.high[:1].repeat(39,1))
        with self.assertRaises(ValueError):
            gate.audit(0,1)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_gpu_matches_cpu(self):
        a,b = self.evaluate('cpu'),self.evaluate('cuda')
        for site,row in a.items():
            for f in ('switches','valid','interrupted','inside','bad','fail','double_ok','covered'):
                self.assertEqual(row[f],b[site][f])
            if row['valid']:
                for f in flow.FIELDS:
                    self.assertAlmostEqual(row[f+'_max'],b[site][f+'_max'],places=8)
