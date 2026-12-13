"""Endpoint continuation must generalize from masked chains in both directions."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from path_extension import extend, _continue


class ExtensionTests(unittest.TestCase):
    def test_line_has_ordered_continuations_without_duplicate_endpoints(self):
        x = torch.linspace(-1.,1.,401)[:,None]
        state = torch.random.get_rng_state()
        prefix,suffix,rows = extend(x)
        self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
        self.assertEqual(len(rows),4)
        self.assertTrue(len(prefix)>0 and len(suffix)>0)
        self.assertTrue((torch.cat((prefix,x,suffix)).diff(dim=0)>0).all())
        self.assertEqual(prefix.dtype,x.dtype)
        self.assertEqual(suffix.device,x.device)
        for r in rows:
            self.assertEqual((r['passed'],r['accepted']),(1,1))
            self.assertLessEqual(max(r['max_error'],r['reverse_max']),.05)
            self.assertEqual(r['n_fit']+r['n_hidden'],len(x))
            self.assertEqual(r['count'],len(prefix if r['side']=='prefix' else suffix))

    def test_hidden_corner_is_not_used_to_fit_displacement(self):
        a = torch.linspace(-1.,1.,401,dtype=torch.double)
        x = torch.stack((a,torch.relu(a-.85)),1)
        p,s,rows = extend(x)
        self.assertGreater(len(p),0)
        self.assertEqual(s.shape,(0,2))
        for r in rows:
            if r['side']=='suffix':
                self.assertLess(r['fit_rms'],1.e-6)
                self.assertGreater(r['max_error'],.05)
                self.assertEqual((r['passed'],r['accepted'],r['count']),(0,0,0))
        a,b,_ = extend(x.flip(0))
        self.assertEqual(len(a),0)
        torch.testing.assert_close(b,p.flip(0))

    def test_both_ends_rejected_and_gap_guard(self):
        a = torch.linspace(-1.,1.,401,dtype=torch.double)
        x = torch.stack((a,torch.relu(a.abs()-.85)),1)
        p,s,rows = extend(x)
        self.assertEqual(len(p)+len(s),0)
        self.assertTrue(all(not r['accepted'] for r in rows))
        x[-1,0] = 1.e6
        _,s,rows = extend(x)
        self.assertEqual(len(s),0)
        self.assertTrue(all(not r['passed'] for r in rows if r['side']=='suffix'))

    def test_reject_stalled_and_unbounded_recurrences(self):
        arc = np.linspace(0.,4.,201)
        self.assertIsNone(_continue(np.ones((201,1)),arc,2.,1.))
        self.assertIsNone(_continue(arc[:,None],arc,100.,1.))
        with self.assertRaises(ValueError):
            extend(torch.zeros(101,1))
