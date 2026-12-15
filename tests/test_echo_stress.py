"""Independent Klein derivative and orientation checks on an offset mesh."""
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import echo_rank_report
    import report
    import echo_stress as stress
    from manifolds.datasets import klein_embedding
    from pilot import MoE_BottleneckNet,smooth
    from report import rows


class TestKleinStress(unittest.TestCase):
    def test_gluing_and_signed_edges(self):
        n = 8
        q,edges = stress.grid(n,'cpu')
        self.assertEqual(tuple(q[0].tolist()),(.25/n,.5/n))
        self.assertEqual(int(edges[2].sum()),2*n)
        m = torch.zeros(len(q),dtype=torch.bool)
        m[-n+1],m[n-2] = True,True
        j = torch.eye(2,dtype=torch.double).repeat(len(q),1,1)
        g = q[:,0]
        def read():
            return stress.summary(q,edges,j,g,m)
        self.assertEqual(read()['join_flips'],1)
        j[n-2,1,1] = -1.
        r = read()
        self.assertEqual((r['edges'],r['flips'],r['cos_min'],r['jump_max']),(1,0,1.,0.))
        j[n-2,0,0] = .01
        self.assertAlmostEqual(read()['sigma_min'],.01)
        j[n-2,0,0] = 0
        self.assertEqual((read()['zeros'],read()['sigma_min']),(1,0.))
        m.zero_()
        self.assertNotIn('sigma_min',read())
        m.fill_(True)
        self.assertEqual(read()['edges'],3*n*n)

    def test_observation_jvp_against_shared_embedding(self):
        torch.manual_seed(33)
        net = smooth(MoE_BottleneckNet(64,n_experts=2),18.).double().requires_grad_(False)
        lift = torch.linalg.qr(torch.randn(64,4,dtype=torch.double)).Q.T
        q = stress.grid(8,'cpu')[0][::9]
        s,j = stress.jet(net,q,lift)
        def calc(a):
            native = torch.from_numpy(klein_embedding(*(a.numpy().T*(2*torch.pi))))
            h = stress.encode(net,native@lift)
            return native,torch.stack([e.encoder(h) for e in net.moe.experts],1)
        for d,b in enumerate(torch.eye(2,dtype=q.dtype)):
            x,z = calc(q+1.e-6*b)
            x0,z0 = calc(q-1.e-6*b)
            expected = (z-z0)/(x-x0).norm(dim=1)[:,None,None]
            torch.testing.assert_close(j[...,d],expected,atol=1.e-8,rtol=1.e-6)
        r = stress.measure(net,8,lift)
        self.assertEqual(sum(v['vertices'] for v in r if v['domain']=='A'),64)
        for v in r:
            k = v['expert']
            mask = s.argmax(1)==k if v['domain']=='A' else s.amax(1)-s[:,k]<.5
            if mask.any():
                self.assertLessEqual(v['sigma_min'],torch.linalg.svdvals(j[mask,k])[:,-1].min()+1.e-10)

    def test_unique_heads_and_optional_dense(self):
        net = smooth(MoE_BottleneckNet(64,n_experts=2),18.).double().requires_grad_(False)
        new = deepcopy(net)
        new.moe.experts[1].encoder[-1].weight.mul_(2)
        with TemporaryDirectory() as tmp,patch.object(stress,'OUT',Path(tmp)),\
             patch.object(stress,'model',return_value=net),\
             patch.object(stress,'restore',side_effect=[net,new,new,new]),\
             patch.object(stress,'measure',wraps=stress.measure) as measure:
            stem = 'klein_1_11_diffusion_3'
            (Path(tmp)/'echoDense'/stem).mkdir(parents=True)
            stress.run('echoFine','klein',1,11,'diffusion',3,grid=8,device='cpu')
            data = rows(Path(tmp)/'echoFine'/stem/'fine.csv')
            self.assertEqual({r['arm'] for r in data},{'source','center','ring','dense','buffer'})
            self.assertEqual(measure.call_count,2)
            self.assertEqual(len(data),20)

    def test_paired_fine_census_rejects_wrong_mesh_or_unmatched_head(self):
        training,batches = [],{}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(7):
                stem = f'klein_1_{i}_diffusion_0'
                path = root/'echoFine'/stem/'fine.csv'
                path.parent.mkdir(parents=True)
                path.touch()
                batch = batches[path] = []
                arms = ('center','ring')+(('dense','buffer') if i<4 else ())
                for k in range(8):
                    fields = dict(name='klein',data_seed='1',seed=str(i),mode='diffusion',
                                  trial='0',expert=str(k))
                    for arm in arms:
                        training.append(dict(**fields,stem=stem,arm=arm,same_head=1,same_model=1,
                                             phase='diffusion',cohort='paired'))
                    for arm in ('source',*arms):
                        for domain in ('A','U'):
                            batch.append(dict(**fields,arm=arm,domain=domain,grid='512',vertices='32768',
                                              edges='91000',flips='0',join_edges='20',join_flips='0',
                                              zeros='0',sigma_min='.5',det='1.',gap='0',cos_min='.9',
                                              jump_max='.1',u=str(.25/512),v=str(.5/512)))
            with patch.object(echo_rank_report,'collect',return_value={'head_training':training}),\
                 patch.object(report,'rows',side_effect=batches.__getitem__):
                self.assertEqual(len(stress.collect(root)),464)
                for key,bad in [('grid','256'),('u','0'),('gap','.5'),('sigma_min','nan'),
                                ('edges','90000'),('join_flips','1'),('jump_max','.2')]:
                    with self.subTest(field=key),patch.dict(batch[-1],{key:bad}):
                        with self.assertRaises(ValueError):
                            stress.collect(root)
                batch.pop()
                with self.assertRaises(ValueError):
                    stress.collect(root)
