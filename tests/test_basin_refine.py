"""CPU checks for two successive training-only refinements of a stress cover."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import basin_refine as br
    from pilot import MoE_BottleneckNet


class TestBasinRefine(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.net = MoE_BottleneckNet(64,n_experts=8).eval().requires_grad_(False)
        self.x = torch.randn(24,64)

    def test_inactive_is_identity(self):
        net = deepcopy(self.net)
        screen = [dict(expert=i,selected=0) for i in range(8)]
        with patch.object(br,'targets',return_value=(br.feature(net,self.x),{},screen)), \
             patch.object(br,'teachers',return_value=({},screen)), \
             patch.object(br,'teach') as teach,patch.object(br,'fit') as fit:
            for stage in br.STAGES:
                selected,_,row = br.step(net,self.x,stage,11)
                self.assertEqual((selected,row['head_steps'],row['steps']),([],0,0))
                self.assertEqual(row['before_gate'],row['gate'])
            teach.assert_not_called()
            fit.assert_not_called()
        torch.testing.assert_close(net.state_dict(),self.net.state_dict(),atol=0,rtol=0)

    def test_split_the_new_child_and_restore_lineage(self):
        def teachers(x,s):
            self.assertEqual(s.shape,(len(x),9))
            return {8:None},[dict(expert=i,selected=int(i==8)) for i in range(9)]
        def teach(net,h,labels,arm,seed):
            br.expand(net,list(labels))
            net.requires_grad_(False)
        def fit(net,x,seed,arm):
            self.assertEqual(arm,'difference')
            return dict(observations=br.digest(x),steps=3000,batch=128,
                        gate=br.digest(net.moe.gate(br.feature(net,x))))
        screen = [dict(expert=i,conflicts=int(i==3)) for i in range(8)]
        source = SimpleNamespace(high=self.x)
        with tempfile.TemporaryDirectory() as root,patch.object(br,'OUT',Path(root)), \
             patch.object(br,'model',side_effect=lambda *a,**kw:deepcopy(self.net)), \
             patch.object(br,'dataset',return_value=source),patch.object(br,'fit',side_effect=fit), \
             patch.object(br,'targets',return_value=(br.feature(self.net,self.x),{3:None},screen)) as targets, \
             patch.object(br,'teachers',side_effect=teachers),patch.object(br,'teach',side_effect=teach) as train:
            args = 'lorenz',1,11,'diffusion',2
            group = br.key(*args)
            parent = Path(root)/'basinFit'/group
            parent.mkdir(parents=True)
            row = dict(name='lorenz',data_seed=1,seed=11,mode='diffusion',trial=2,k=8,
                       observations=br.digest(self.x),arms='stress_probe',reset=0)
            br.table(parent/'training.csv',[row])
            br.train('test',*args,device='cpu')
            self.assertEqual(targets.call_args.kwargs['fallback'],.25)
            self.assertEqual([c.args[3] for c in train.call_args_list],['residual','island'])
            folder = Path(root)/'test'/group
            a,b = br.rows(folder/'training.csv')
            self.assertEqual((a['k'],b['before_k'],b['k']),('9','9','10'))
            self.assertEqual(a['gate'],b['before_gate'])
            ck = torch.load(folder/'final.pth',weights_only=True)
            self.assertEqual(ck['parents'],[*range(8),3,3])
            self.assertEqual(br.refined(folder,'lorenz').moe.n_experts,10)
            ck['parents'][-1] = 5
            br.save_state(folder/'final.pth',ck)
            with self.assertRaisesRegex(ValueError,'parent'):
                br.refined(folder,'lorenz')
            br.table(parent/'training.csv',[dict(row,arms='local_probe')])
            with self.assertRaisesRegex(ValueError,'stress'):
                br.train('other',*args,device='cpu')
