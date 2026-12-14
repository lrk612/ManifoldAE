"""Point, secant and chart-wide safeguards on actual decoded residuals."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from trust_fit import inspect,shorten


def col(*values):
    return torch.tensor(values,dtype=torch.double)[:,None]


class TrustFitTests(unittest.TestCase):
    def test_point_threshold_includes_equality_and_rejects_nonfinite(self):
        x,old = col(0.,2.),col(.5,.8)
        trial = inspect(x,old,col(.5001,.1),.1,col(1.))
        self.assertTrue(trial.rms_ok)
        self.assertEqual(trial.points.tolist(),[0])
        self.assertFalse(trial.valid())
        self.assertTrue(inspect(x,old,col(.5,.1),.1,col(1.)).valid())
        with self.assertRaises(ArithmeticError):
            inspect(x,old,col(float('nan'),0.),.1,col(1.))

    def test_same_failure_count_does_not_allow_a_new_failed_pair(self):
        x = col(0.,1/32,1.,1.+1/32)
        old = col(1/64,-1/64,0.,0.)
        trial = inspect(x,old,old.flip(0),1.,col(1.))
        self.assertTrue(trial.rms_ok)
        self.assertEqual(len(trial.points),0)
        self.assertEqual(trial.stats,dict(pairs=6,before=1,after=1,lost=1,rescued=1))
        self.assertEqual(trial.pairs.tolist(),[[2,3]])
        self.assertFalse(trial.valid())

    def test_old_failures_can_be_repaired_or_remain(self):
        x = col(0.,1/32,2.,2.+1/32)
        old = col(.125,.0625,.125,.0625)
        trial = inspect(x,old,col(.08,.04,.01,.01),1.,col(1.))
        self.assertEqual(trial.stats['rescued'],1)
        self.assertEqual(trial.stats['after'],1)
        self.assertTrue(trial.valid())
        accepted,alpha = shorten(trial,self.fail,x,old,1.)
        self.assertIs(accepted,trial)
        self.assertEqual(alpha,1.)

    def test_point_and_rms_limits_along_a_ray(self):
        x = col(0.,1.)
        for old,end,point,limit in [(col(0.,.2),col(.1,0.),True,.5),
                                    (col(.01,0.),col(-.04,0.),False,.4)]:
            def replay(c):
                return inspect(x,old,old+c*(end-old),1.,c)
            start = replay(col(1.))
            self.assertEqual(start.rms_ok,point)
            self.assertEqual(bool(len(start.points)),point)
            self.assertEqual(start.stats['lost'],0)
            final,alpha = shorten(start,replay,x,old,1.)
            self.assertAlmostEqual(alpha,.9*.995*limit)
            self.assertTrue(final.valid())
            torch.testing.assert_close(final.coef,col(alpha))
            torch.testing.assert_close(final.residual,old+alpha*(end-old))

    def test_nonlinear_replay_can_reject_the_first_secant_step(self):
        x,old = col(0.,.02),col(.04,.04)
        runs = []
        def decode(a):
            return old*(1.-a)-col(0.,.04)*a*(1.+.5*(1.-a))
        def replay(c):
            trial = inspect(x,old,decode(c),1.,c)
            runs.append(trial)
            return trial
        final,alpha = shorten(replay(col(1.)),replay,x,old,1.)
        # Linear interpolation predicts a safe gap at .9*.995*.5. The actual
        # curved residual is still too steep, so a second check is necessary.
        self.assertGreaterEqual(len(runs),3)
        self.assertAlmostEqual(float(runs[1].coef),.9*.995*.5)
        self.assertEqual(runs[1].stats['lost'],1)
        self.assertTrue(0.<alpha<float(runs[1].coef))
        self.assertTrue(final.valid())
        torch.testing.assert_close(final.coef,col(alpha))
        torch.testing.assert_close(final.residual,decode(alpha))

    def test_outward_rms_direction_replays_exact_zero(self):
        x,old = col(0.,1.),col(.01,0.)
        def replay(c):
            return inspect(x,old,old*(1.+c),1.,c)
        start = replay(col(1.))
        self.assertFalse(start.rms_ok)
        final,alpha = shorten(start,replay,x,old,1.)
        self.assertEqual(alpha,0.)
        self.assertTrue(final.valid())
        self.assertTrue(torch.equal(final.residual,old))
        self.assertTrue(torch.equal(final.coef,col(0.)))


if __name__=='__main__':
    unittest.main()
