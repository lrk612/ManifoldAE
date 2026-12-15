"""Check analytic surface evaluation without fitting new charts."""
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import chord_draw as draw
    import island_surface as surface
    import island_surface_draw as audit
    import score
    from pilot import MoE_BottleneckNet
    from sector_split import expand


class TestSurfaceDraw(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(212)
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(TemporaryDirectory()))
        stack.enter_context(patch.object(surface,'OUT',root))
        self.base = MoE_BottleneckNet(64,intrinsic_dim=2,n_experts=4).eval()
        self.base.data_seed = 1
        self.models = {arm:deepcopy(self.base) for arm in audit.ARMS}
        for arm in ('axis','quarter'):
            expand(self.models[arm],[1])
        self.models['quarter'] = deepcopy(self.models['axis'])
        self.load = stack.enter_context(patch.object(surface,'model',side_effect=
                                        lambda folder,name,arm,device:self.models[arm]))
        self.x = torch.randn(12,64)

    def setup_training(self,key,split):
        folder = surface.location(*key)
        folder.mkdir(parents=True)
        surface.table(folder/'training.csv',[dict(arm=a,selected=int(split),steps=3000,
                      observations=draw.digest(self.x)) for a in (audit.ARMS if split else audit.ARMS[:1])])
        return folder

    def test_raw_matches_geometry_scan_including_mobius_midpoints(self):
        net = self.base.double()
        for name in surface.SURFACES:
            expected = score.scan(net,name,n=9)
            pts = audit.points(name,'scan',9)
            self.assertEqual(torch.equal(pts,audit.points(name,'mesh',9)),name!='mobius')
            raw,timed = audit.reconstruction(net,pts)
            for metric in ('hard','soft','hard_max','soft_max','hard_ok','soft_ok'):
                self.assertAlmostEqual(raw[metric],expected[metric],places=12)
            self.assertEqual(raw['hard'],timed['hard'])

    def test_distinct_quarter_is_measured_and_clean_sampling_rejected(self):
        key = 'test','torus','clean',11
        folder = self.setup_training(key,True)
        with torch.no_grad():
            self.models['quarter'].moe.gate.center.add_(.02)
        with patch.object(audit,'GRIDS',(('mesh',8),('scan',10))):
            audit.run(*key)
        data = surface.rows(folder/'reconstruction.csv')
        self.assertEqual(len(data),16)
        self.assertEqual({r['reuse'] for r in data},{''})
        self.assertEqual({(r['sample_set'],r['n']) for r in data},{('mesh','64'),('scan','100')})
        with self.assertRaisesRegex(ValueError,'diffusion'):
            audit.run(*key,generate=True)

    def test_paired_generation_reuses_unsplit_and_identical_arms(self):
        ds = SimpleNamespace(project_down=lambda y:y[:,:4])
        ck = dict(model=self.base.autoencoder.state_dict(),
                  meta=dict(data_seed=1,seed=11,mode='diffusion',observations=draw.digest(self.x)))
        def sample(net,ds,initial_noise,num_samples,steps,t_speciation,hard):
            self.assertIsInstance(net,draw.TimedDenoiser)
            self.assertEqual((num_samples,steps,t_speciation),(5000,100,.61))
            return (ds.high+float(hard),)
        for split,count in [(False,1),(True,3)]:
            key = str(split),'klein','diffusion',11
            folder = self.setup_training(key,split)
            with patch.object(surface,'prepare',return_value=(ds,self.x,self.x[:,:4])), \
                 patch.object(surface,'read',return_value=ck),patch.object(surface,'load',return_value=self.base), \
                 patch.object(draw.noise,'local_time',return_value=.61),patch.object(draw.noise,'fit') as fit, \
                 patch.object(draw.phase2,'sample',side_effect=sample) as calls:
                audit.run(*key,generate=True,device='cpu')
                self.assertEqual((fit.call_count,calls.call_count),(count,count*6))
                self.assertTrue(all(c.kwargs['routing'] is not None for c in fit.call_args_list))
                with self.assertRaises(FileExistsError):
                    audit.run(*key,generate=True,device='cpu')
            data = surface.rows(folder/'samples.csv')
            self.assertEqual(len(data),24)
            self.assertEqual(len({r['initial'] for r in data}),3)
            for r in data:
                reuse = 'axis' if split and r['arm']=='quarter' else ''
                if not split and r['arm']!='difference':
                    reuse = 'difference'
                self.assertEqual((r['name'],r['reuse'],r['policy']),('klein',reuse,'timed'))
                self.assertAlmostEqual(float(r['w1']),2. if r['mode']=='hard' else 0.,places=6)
