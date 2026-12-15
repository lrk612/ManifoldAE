"""Synthetic parity diagnostics. No CUDA or saved fields required."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import span_parity as parity


class TestSpanParity(unittest.TestCase):
    def test_native_geometry(self):
        masks = parity.regions()
        self.assertEqual(masks.shape,(5,20000))
        self.assertTrue((masks[1:].sum(0)==1).all())
        self.assertTrue(masks[1].reshape(200,100)[34,50])
        self.assertTrue(masks[-1].reshape(200,100)[0,0])
        self.assertTrue((masks.sum(1)>0).all())
        # A parity flip confined to core donors cannot affect pure fluid.
        diff = masks[1].repeat(2).double()[None,:]
        e = parity.energy(diff,masks)
        self.assertEqual(e[0,-1],0.)
        self.assertEqual(e[0,0],e[0,1])

    def test_midpoint_and_period(self):
        masks = torch.cat((torch.ones(1,4,dtype=torch.bool),torch.eye(4,dtype=torch.bool)))
        x = torch.zeros(9,8,dtype=torch.double)
        x[1::2,0] = 2.
        x[:,3] = torch.arange(len(x))
        data = list(parity.temporal(x,1.,masks))
        for r in data:
            if r['kind']=='midpoint' and r['half_spacing']==25:
                self.assertEqual(r['frames'],4 if r['split']=='odd' else 3)
                self.assertEqual(r['energy_share'],float(r['region'] in ('core','all')))
                if r['region']=='core':
                    self.assertAlmostEqual(r['nrmse'],2**.5)
            if r['region']=='core' and not (r['kind']=='midpoint' and r['half_spacing']==25):
                self.assertEqual(r['nrmse'],0.)
        # The second channel is included; train scale is supplied and never refit.
        x[:,7] = 1.
        p = torch.eye(8,dtype=x.dtype)[:,[0,3]]
        energy = parity.projection(x,p,2.,masks)
        obs = list(parity.summarize(energy,masks,'projection','test'))
        self.assertAlmostEqual(obs[0]['nrmse'],2/8**.5)
        self.assertAlmostEqual(obs[-1]['nrmse'],2**.5)
        self.assertAlmostEqual(sum(r['contribution']**2 for r in obs[1:]),obs[0]['nrmse']**2)
        self.assertEqual(obs[-1]['energy_share'],1.)
        self.assertEqual(obs[-1]['above_05'],9)
