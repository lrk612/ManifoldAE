"""Host scheduling, archive pairing and fixed-gate sampling checks without CUDA."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import span_cylinder as cyl


class TestSpanCylinder(unittest.TestCase):
    def test_temporary_variant(self):
        original = (cyl.ROOT/'data/cylinder_lbm.cu').read_text(encoding='utf8')
        code = cyl.variant(original)
        self.assertEqual(code.split('int main(')[0],original.split('int main(')[0])
        self.assertIn('k <= burn + (samples - 1) * stride',code)
        self.assertIn('k < start ? stride : stride / 8',code)
        self.assertIn('if (save && k >= start)',code)
        with self.assertRaises(ValueError):
            cyl.variant(code)
        commands = []

        def invoke(command,check):
            self.assertTrue(check)
            commands.append(command)
            if len(commands)==1:
                self.assertEqual(command[-3].read_text(encoding='utf8'),code)
            else:
                raise RuntimeError('mocked simulation error')

        with TemporaryDirectory() as tmp,patch.object(cyl,'OUT',Path(tmp)), \
                patch.object(torch.cuda,'is_available',return_value=True), \
                patch.object(torch.cuda,'get_device_capability',return_value=(8,6)), \
                patch.dict(cyl.os.environ,NVCC=''),patch.object(cyl.shutil,'which',return_value=None), \
                patch.object(cyl.subprocess,'run',invoke):
            with self.assertRaisesRegex(RuntimeError,'mocked simulation'):
                cyl.simulate()
            self.assertFalse(list(Path(tmp).iterdir()))
        self.assertEqual(commands[0][:5],['/usr/local/cuda-12.1/bin/nvcc','-O3','-std=c++17',
                                          '-arch=sm_86','--fmad=false'])
        self.assertEqual(commands[1][-4:],['500','50000','200','0.0'])

    def test_bilinear_blocks(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'tail.bin'
            values = np.random.default_rng(1).normal(size=(33,2,380,180)).astype('f')
            values.tofile(path)
            expected = torch.nn.functional.interpolate(torch.from_numpy(values),size=(200,100),
                                                       mode='bilinear',align_corners=False)
            self.assertTrue(torch.equal(expected,cyl.read_tail(path,len(values))))
            with self.assertRaises(ValueError):
                cyl.read_tail(path)

    def test_identity_and_rates(self):
        t = torch.arange(cyl.COUNT,dtype=torch.double)-100.5
        dense = t[:,None]
        ref = dense[::8].clone()
        self.assertEqual(cyl.pair(dense,ref)['coarse_max_abs'],0.)
        ref[50]+=1.e-9
        with self.assertRaisesRegex(ValueError,'test frames differ'):
            cyl.pair(dense,ref)
        logits = torch.stack((-t,t),1)*.4
        y = torch.zeros(len(t),2,64,dtype=t.dtype)
        y[:,1] = .03
        err = y.square().mean(-1).sqrt()
        base = list(cyl.measure(logits,err,y,1.,1.))
        wide = list(cyl.measure(logits,err,y,1.,.1))
        self.assertEqual([r['frames'] for r in base],[100,199,397,793])
        self.assertEqual([r['safe'] for r in base],[0,0,0,1])
        self.assertEqual([r['safe'] for r in wide],[1,1,1,1])
        for a,b in zip(base,wide):
            self.assertEqual(a['owner'],b['owner'])
            self.assertEqual(a['both_ok'],1)
            self.assertAlmostEqual(a['gap_max'],.03)
        row = {k:str(v) for k,v in base[0].items()}
        cyl.check_coarse(base[0],row)
        with self.assertRaises(ValueError):
            cyl.check_coarse(wide[0],row)
        with self.assertRaises(ValueError):
            list(cyl.measure(logits,err,y,1.,0.))
