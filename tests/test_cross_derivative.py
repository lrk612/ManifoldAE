"""Check train-only stencils and the hard constraint on chart coordinates."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from cross_derivative import ordered, transfer_loss, feature, fit, ARMS, EXTRA
    from cross_report import paired, controls, DRAWS
    from cross_flow_eval import trajectory
    from cross_domain import checks
    from pilot import smooth, MoE_BottleneckNet


class CrossDerivative(unittest.TestCase):
    def test_all_directions_and_threshold(self):
        score = torch.tensor([[.5,0.,.1],[-1.,1.,-.5]])
        self.assertEqual(ordered(score).tolist(),
                         [[0,0,1],[0,0,2],[0,1,0],[0,1,2],[0,2,0],[0,2,1]])

    def test_stencil_agrees_with_individual_network_derivatives(self):
        torch.manual_seed(2)
        for d in (1,2):
            net = smooth(MoE_BottleneckNet(64,intrinsic_dim=d,n_experts=3),6.).double()
            net.requires_grad_(False)
            net.autoencoder.decoder.requires_grad_(True)
            z = torch.randn(2,d,dtype=torch.double)
            src,dst = torch.tensor([0,2]),torch.tensor([2,1])
            step = 1.e-5*torch.eye(d,dtype=z.dtype)
            delta = torch.cat([z.new_zeros(1,d),step,-step])
            loss,relative = transfer_loss(net,z,src,dst,delta,2.)
            zero,first = [],[]
            for u,i,j in zip(z,src,dst):
                a,b = net.moe.experts[i],net.moe.experts[j]
                def decode(v):
                    return net.autoencoder.decode(a.decoder(v))
                def residual(v):
                    y = decode(v)
                    h = feature(net,y[None])
                    return net.autoencoder.decode(b(h)[0])[0]-y
                zero.append(residual(u).square().sum()/2)
                jac = torch.autograd.functional.jacobian
                first.append(jac(residual,u).square().sum()/jac(decode,u).square().sum())
            torch.testing.assert_close(loss,torch.stack(zero).mean())
            torch.testing.assert_close(relative,torch.stack(first).mean(),atol=1.e-7,rtol=1.e-7)
            relative.backward()
            self.assertGreater(net.autoencoder.decoder[0].weight.grad.abs().max().item(),0.)

    def test_decoder_only_controls(self):
        torch.manual_seed(9)
        x = torch.randn(72,64)
        ref = smooth(MoE_BottleneckNet(64,intrinsic_dim=2,n_experts=3),6.)
        outputs = []
        for arm in ARMS+EXTRA:
            net = deepcopy(ref)
            meta = fit(net,x,arm,17,6,8)
            for key,value in net.state_dict().items():
                if '.decoder.' not in key:
                    self.assertTrue(torch.equal(value,ref.state_dict()[key]))
            outputs.append(meta)
        self.assertGreater(outputs[0]['train_pairs'],0)
        self.assertEqual(outputs,[outputs[0]]*4)

    def test_reject_shifted_chart_and_unpaired_noise(self):
        details = dict(source='path',pair_hash='pairs',gate_hash='gate',coord_hash='z',
                       train_edges=70,train_pairs=14,batch=16,steps=8,data_seed=1)
        rows = [dict(arm=k,**details) for k in ARMS+EXTRA]
        controls(rows,'trial')
        rows[0]['coord_hash'] = 'changed'
        with self.assertRaises(ValueError):
            controls(rows,'trial')
        ref = [dict(mode=mode,draw=d,initial=str(d),switch=.71,n=5000,steps=100,
                    parameters=300,soft_delta=0.,w1=.1)
               for d in DRAWS for mode in ('soft','hard')]
        samples = [dict(arm=k,**r) for k in ARMS+EXTRA for r in ref]
        self.assertEqual(len(paired(samples,ref,'trial')),30)
        samples[0]['initial'] = 'unmatched'
        with self.assertRaises(ValueError):
            paired(samples,ref,'trial')

    def test_no_switch_between_trajectories_and_bidirectional_counts(self):
        torch.manual_seed(8)
        net = MoE_BottleneckNet(64,intrinsic_dim=2,n_experts=8).double()
        x = torch.randn(128,64,dtype=torch.double)
        scores = net.moe.gate(feature(net,x))
        ids = scores.argmax(1)
        a = x[0]
        b = x[torch.where(ids!=ids[0])[0][0]]
        separate = torch.stack([a.expand(4,-1),b.expand(4,-1)])
        _,edges = trajectory(net,separate,1.)
        self.assertEqual(edges,[])
        mixed = separate.clone()
        mixed[0,2:] = b
        records,edges = trajectory(net,mixed,1.)
        self.assertEqual([r['switches'] for r in records],[1,0])
        self.assertEqual((edges[0]['path'],edges[0]['index']),(0,1))
        self.assertGreater(edges[0]['c1'],0.)
        pairs = ordered(scores)
        with torch.no_grad():
            result = checks(net,x,pairs,1.)
        self.assertEqual(result['checks'],len(pairs))
        self.assertLessEqual(result['both_bad'],result['outside'])


if __name__=='__main__':
    unittest.main()
