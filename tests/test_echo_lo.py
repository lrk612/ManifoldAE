"""LO phase and amplitude accounting on two synthetic pixels."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import echo_lo as lo


def fields():
    amplitude = np.ones(10000)
    amplitude[5400:6000] = 1.2
    amplitude[8000:] = 1.4
    phases = np.zeros((10000,2))
    phases[8000:] = [.3,-.3]
    z = amplitude[:,None]*np.exp(1j*(phases-.016*np.arange(10000)[:,None]))
    return np.stack((z.real,z.imag),1).astype('f')[:,:,None,:]


class TestEchoLo(unittest.TestCase):
    def test_rotation_and_templates(self):
        x = fields()
        with patch.object(lo,'SHAPE',x.shape):
            train,val,test,tail,own = lo.diagnose(x)
        self.assertAlmostEqual(train['omega_median'],-.8,places=5)
        self.assertLess(own['nrmse'],1.e-6)
        m = 1+.2*np.mean(np.arange(4096)*5999//4095>=5400)
        r = np.sqrt(2)*test['scale']
        self.assertAlmostEqual(val['nrmse'],(m-1)/r)
        for row,mean in [(test,m),(tail,1.2)]:
            a = (1.4-mean)**2
            p = 2*1.4*mean*(1-np.cos(.3))
            self.assertAlmostEqual(row['amplitude_nrmse'],np.sqrt(a)/r)
            self.assertAlmostEqual(row['phase_nrmse'],np.sqrt(p)/r)
            self.assertAlmostEqual(row['phase_fraction'],p/(a+p))
        x[3000] = 0
        with patch.object(lo,'SHAPE',x.shape),self.assertRaisesRegex(ValueError,'phase reference'):
            lo.diagnose(x)

    def test_archive_and_collect(self):
        x = fields()
        with TemporaryDirectory() as tmp,patch.object(lo,'SHAPE',x.shape),patch.object(lo,'OUT',Path(tmp)):
            root = Path(tmp)
            (root/'data/raw').mkdir(parents=True)
            np.save(root/'data/raw/lo.npy',x)
            lo.run('echoLo','lo',root)
            with self.assertRaises(FileExistsError):
                lo.run('echoLo','lo',root)
            out = {}
            lo.collect(root,out)
            self.assertEqual(len(out['lo']),5)
            out['lo'][2]['phase_fraction'] = '0'
            with patch.object(lo,'rows',return_value=out['lo']),self.assertRaises(ValueError):
                lo.collect(root,{})
