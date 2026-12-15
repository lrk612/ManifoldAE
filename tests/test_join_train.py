"""Small CPU checks for the matched graph, noisy targets and seam evaluation."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import ability_sample
    import join_flow
    import join_surface
    import join_train as train
    from noise import NoiseEncoder
    from pilot import MoE_BottleneckNet, smooth


def fixture():
    torch.manual_seed(21)
    net = smooth(MoE_BottleneckNet(64,intrinsic_dim=2,n_experts=2),6.).eval()
    net.data_seed = 1
    x = torch.randn(12,64)
    # Divide the small fixture into equal halves to guarantee crossing edges.
    with torch.no_grad():
        h = train.feature(net,x)
        axis = int(h.std(0).argmax())
        cut = h[:,axis].sort().values[5:7].mean()
        gate = net.moe.gate = torch.nn.Linear(64,2)
        gate.weight.zero_()
        gate.weight[0,axis] = 10
        gate.bias.zero_()
        gate.bias[0] = -10*cut
        adapter = NoiseEncoder(64)
        adapter.net[-1].bias.fill_(.125)
    return net,x,adapter


class JoinTrain(unittest.TestCase):
    def test_slope_normalizes_each_secant_and_handles_duplicates(self):
        pts = torch.tensor([[[0.,0.],[0.,5.]],[[0.,0.],[2.,0.]]],dtype=torch.double)
        r = torch.tensor([[[0.,0.],[3.,4.]],[[1.,1.],[1.,5.]]],dtype=torch.double)
        self.assertAlmostEqual(train.slope(r,pts,1.).item(),(1+4)/2)
        self.assertAlmostEqual(train.slope(3*r+7,3*pts-2,9.).item(),2.5)
        self.assertAlmostEqual(train.slope(r[:1],pts[:1]*0,2.).item(),25/.00002)

    def test_reverse_edge_splits_the_same_error_and_all_gradients(self):
        # The last edge exercises the denominator floor and its scale derivative.
        torch.manual_seed(5)
        a,b = (torch.randn(3,2,4,dtype=torch.double,requires_grad=True) for _ in range(2))
        x = torch.tensor([[[0.,0.],[3.,4.]],[[1.,2.],[1.,3.]],[[1.,1.],[1.,1.]]],
                         dtype=torch.double,requires_grad=True)
        scale = torch.tensor(3.,dtype=torch.double,requires_grad=True)
        def loss(left,right,part):
            r = torch.cat((left,right.flip(1)))
            points = torch.cat((x,x.flip(1)))
            return train.slope(r,points,scale,part)
        full = loss(a,b,None)
        common = loss(a,b,'common')
        difference = loss(a,b,'difference')
        torch.testing.assert_close(full,common+difference)
        torch.testing.assert_close(common,train.slope((a+b)/2,x,scale))
        torch.testing.assert_close(difference,train.slope((a-b)/2,x,scale))
        self.assertEqual(loss(a,a,'difference').item(),0.)
        self.assertEqual(loss(a,-a,'common').item(),0.)
        variables = (a,b,x,scale)
        actual = torch.autograd.grad(full,variables)
        parts = torch.autograd.grad(common+difference,variables)
        for g,p in zip(actual,parts):
            torch.testing.assert_close(g,p,rtol=1.e-12,atol=1.e-12)
        with self.assertRaises(ValueError):
            loss(a,b,'unknown')

    def test_replay_uses_an_independent_stream_and_the_noisy_encoder(self):
        net,x,adapter = fixture()
        state = torch.random.get_rng_state()
        h,w,y = train.replay(net,x,9,17,adapter,.6)
        self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
        torch.rand(37)
        other = train.replay(net,x,9,17,adapter,.6)
        for a,b in zip((h,w,y),other):
            self.assertFalse(a.requires_grad)
            self.assertTrue(torch.equal(a,b))
        self.assertFalse(torch.equal(h,train.replay(net,x,9,18,adapter,.6)[0]))
        rng = torch.Generator().manual_seed(10017)
        ids = torch.randint(len(x),(9,),generator=rng)
        t = .6+.39*torch.rand((9,1),generator=rng)
        xt = x[ids]*t+(1-t)*torch.randn((9,64),generator=rng)
        torch.testing.assert_close(h,net.autoencoder.encode(xt,t)+adapter(xt,t))
        torch.testing.assert_close(w.sum(1,keepdim=True),2*(.99-t)/.39)

    def test_retention_keeps_initial_branch_targets_and_normalization(self):
        net,x,adapter = fixture()
        bank = train.replay(net,x,11,11,adapter,.7)
        target = bank[2].clone()
        self.assertEqual(train.retention(net,bank,torch.arange(11),3.).item(),0.)
        with torch.no_grad():
            net.autoencoder.decoder[-1].bias[0] += .5
        index = torch.tensor([4,9,4,1])
        value = train.retention(net,bank,index,3.)
        torch.testing.assert_close(value,.25*bank[1][index].sum(1).mean()/3.)
        value.backward()
        self.assertGreater(net.autoencoder.decoder[-1].bias.grad[0].item(),0.)
        self.assertTrue(torch.equal(target,bank[2]))
        self.assertTrue(all(p.grad is None for p in adapter.parameters()))

    def test_transfer_starts_at_each_source_and_targets_the_other_expert(self):
        net,x,_ = fixture()
        h = train.feature(net,x).detach()
        owner = net.moe.gate(h).argmax(1)
        left,right = [torch.where(owner==k)[0] for k in (0,1)]
        edge = torch.stack((left[:1],right[:1]),1)
        transfer = train.transfer_loss
        def check(model,z,src,dst,delta,scale):
            self.assertEqual(src.tolist(),[0,0,1,1])
            self.assertEqual(dst.tolist(),[1,1,0,0])
            expected = torch.stack([model.moe.experts[k].encoder(h[i])
                                    for k,i in [(0,left[0]),(1,right[0])]])
            torch.testing.assert_close(z,expected.repeat_interleave(2,0))
            self.assertTrue(z.requires_grad)
            self.assertEqual(delta.shape,(5,2))
            torch.testing.assert_close(delta[1:3],-delta[3:])
            return transfer(model,z,src,dst,delta,scale)
        with patch.object(train,'crossing',return_value=edge), \
             patch.object(train,'transfer_loss',side_effect=check) as calls:
            train.fit(net,x,17,'transfer',steps=6,batch=8)
            self.assertEqual(calls.call_count,6)

    def test_matched_ablation_and_frozen_route(self):
        base,x,adapter = fixture()
        results = []
        flags = {'dual':(0,0,0),'secant':(1,0,0),'common':(1,0,0),'difference':(1,0,0),
                 'transfer':(0,1,0),
                 'joint':(1,1,0),'anchor':(0,0,1),'anchored':(1,1,1)}
        for arm,(s,t,a) in flags.items():
            net = deepcopy(base)
            row = train.fit(net,x,11,arm,adapter,.7,steps=6,batch=8)
            self.assertEqual([row[k] for k in ('secant','position','derivative','retain')],
                             [.01*s,.2*t,.0025*t,a])
            self.assertEqual(bool(row['bank']),bool(a))
            results.append(row)
            diff = [k for k,v in net.state_dict().items() if not torch.equal(v,base.state_dict()[k])]
            self.assertTrue(all(k.startswith(('moe.experts.','autoencoder.decoder.')) for k in diff))
            for prefix in ('moe.experts.0.encoder.','moe.experts.1.decoder.','autoencoder.decoder.'):
                self.assertTrue(any(k.startswith(prefix) for k in diff))
            self.assertFalse(any(p.requires_grad for p in net.parameters()))
        for k in ('edges','candidates','gate','graph','observations'):
            self.assertEqual(len({r[k] for r in results}),1)
        self.assertEqual(results[-1]['bank'],results[-2]['bank'])
        with self.assertRaises(ValueError):
            train.constraints('unknown')

    def test_checkpoint_must_match_metadata_and_frozen_encoder(self):
        net,_,_ = fixture()
        ck = dict(name='circle',seed=11,arm='joint',data_seed=1,model=deepcopy(net.state_dict()))
        with patch.object(train,'weights',return_value=net),patch.object(torch,'load',return_value=ck):
            with self.assertRaises(ValueError):
                train.network('test','circle',17,'joint')
            ck['model']['autoencoder.time_embed.0.bias'].add_(1)
            with self.assertRaises(ValueError):
                train.network('test','circle',11,'joint')

    def test_training_entry_uses_calibrated_adapter_and_frozen_gate(self):
        net,x,adapter = fixture()
        path = MagicMock()
        path.__truediv__.return_value = path
        path.exists.return_value = False
        cfg = SimpleNamespace(name='lorenz',tag='test',arm='anchored',seed=11,device='cpu',steps=6)
        calibrated = MagicMock(switch_time=.7)
        calibrated.atlas.autoencoder.adapter = adapter
        with patch.object(train,'OUT',path),patch.object(train,'network',return_value=net), \
             patch.object(train,'prepare',return_value=(None,x)), \
             patch.object(ability_sample,'changed_model',return_value=(calibrated,False)) as factory, \
             patch.object(train,'save_state') as save,patch.object(train,'table') as table:
            train.run(cfg)
            factory.assert_called_once_with('lorenz',11,'abilityFit','set')
            record = table.call_args.args[1][0]
            self.assertEqual((record['arm'],record['clock'],record['steps']),('anchored',.7,6))
            self.assertTrue(record['bank'])
            self.assertEqual(record['gate'],save.call_args.args[1]['gate'])
            cfg.seed = 29
            with self.assertRaises(ValueError):
                train.run(cfg)
            path.exists.return_value = True
            with self.assertRaises(FileExistsError):
                train.run(cfg)
            save.assert_called_once()


class JoinEvaluation(unittest.TestCase):
    def test_edges_match_by_track_time_and_direction(self):
        old = [dict(path=2,index=i,src=1,dst=0,both=v) for i,v in enumerate((.1,.05,.1))]
        new = [dict(r,both=v) for r,v in zip(old,(.05,.09,.08))]
        self.assertEqual(join_flow.compare(old,new),dict(rescued=1,damaged=1,persistent=1))
        for k in join_flow.LOCATION:
            moved = [dict(new[0],**{k:7}),*new[1:]]
            with self.assertRaises(ValueError):
                join_flow.compare(old,moved)
        with self.assertRaises(ValueError):
            join_flow.compare([],[])

    def test_surface_keeps_source_counts_but_remeasures_encoded_collisions(self):
        base, = join_surface.reference('geometry','circle',11)
        checks = join_surface.reference('domain','circle',11)
        def numeric(row):
            return {k:float(v) if v and v[0].isdigit() else v or None for k,v in row.items()}
        stats = numeric(base)
        domains = [numeric(r) for r in checks]
        join_surface.paired(stats,domains,base,checks,True)
        stats['U_overlap_pairs'] += 1
        stats['A_pl_pass'] -= 1
        domains[0]['outside'] += 1
        join_surface.paired(stats,domains,base,checks,False)
        with self.assertRaises(ValueError):
            join_surface.paired(stats,domains,base,checks,True)
        for k in ('U_pair_opportunities','A_pair_opportunities','seam_edges','ordered_triples'):
            with self.assertRaises(ValueError):
                join_surface.paired(dict(stats,**{k:stats[k]+1}),domains,base,checks,False)
        domains[0]['checks'] += 1
        with self.assertRaises(ValueError):
            join_surface.paired(stats,domains,base,checks,False)


if __name__=='__main__':
    unittest.main()
