"""Controlled examples for residual secants and decoder pushforwards."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1] / 'experiments/atlas'
with patch.object(sys, 'path', [str(ATLAS), *sys.path]):
    from held_pairs import check
    from secant_origin import inspect


class Expert:
    def __init__(self, encode, decode):
        self.encoder = encode
        self.decoder = decode

    def __call__(self, h):
        z = self.encoder(h)
        return self.decoder(z), z


def model(encode=lambda h: h, decode=lambda z: z):
    ae = SimpleNamespace(encode=lambda p, t: p/t, decode=lambda f: f)
    moe = SimpleNamespace(gate=lambda h: h[:, :1]*0, experts=[Expert(encode, decode)])
    return SimpleNamespace(autoencoder=ae, moe=moe)


class SecantOrigin(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([[-2., 0.], [0., 0.], [1., 0.]], dtype=torch.double)
        self.test = torch.tensor([[-1., 0.], [2., 0.], [4., 0.]], dtype=torch.double)

    def test_matches_held_pairs_with_ties_and_duplicates(self):
        net = model(decode=lambda z: -z)
        net.moe.experts *= 3
        # One expert lies exactly at the strict support cutoff.
        net.moe.gate = lambda h: h.new_tensor([0., -.49, -.5]).expand(len(h), -1)
        test = torch.cat((self.test, self.test[:1], self.x[:1]))
        expected = list(check(net, self.x, test))
        rows = inspect(net, self.x, test, block=2)
        self.assertEqual(len(rows), 6)
        for r in rows:
            prior = expected[r['expert']]
            for field in ('pairs', 'bad'):
                self.assertEqual(r[field], prior[r['pair_type']+'_'+field])
            self.assertEqual(r['reversed'], r['bad'])
            if r['pairs']:
                self.assertAlmostEqual(r['rho_mean'], 2.)
                self.assertAlmostEqual(r['cosine_min'], -1.)

    def test_ordinary_reconstruction_has_no_failures(self):
        for r in inspect(model(), self.x, self.test, block=1):
            self.assertEqual(r['bad'], 0)
            self.assertIsNone(r['worst_i'])
            self.assertIsNone(r['rho_mean'])

    def test_flat_encoding_vs_flat_decoder(self):
        flat = inspect(model(encode=lambda h: h*0), self.x, self.test)
        lost = inspect(model(decode=lambda z: z*0), self.x, self.test)
        for a, b in zip(flat, lost):
            self.assertEqual(a['flat'], a['pairs'])
            self.assertIsNone(a['relative_mean'])  # zero training reference
            self.assertEqual(b['flat'], 0)
            self.assertEqual(b['scaled_separated'], b['pairs'])
            self.assertEqual(b['both_near'], 0)
            for r in (a, b):
                self.assertEqual(r['bad'], r['near'])
                self.assertEqual(r['cosine_valid'], 0)
                self.assertIsNone(r['worst_cosine'])
                self.assertEqual(r['reversed'], 0)

    def test_near_fold_with_reference(self):
        # Encodes distinct training anchors normally but squeezes two test sites.
        def code(h):
            return torch.where(h > 1., -.01*h, h)
        r = inspect(model(encode=code), self.x, self.test[1:])[0]
        self.assertAlmostEqual(r['train_nn_slope'], 1.)
        self.assertAlmostEqual(r['worst_relative'], .01)
        self.assertEqual((r['both_near'], r['reversed']), (1, 1))

    def test_rotation_and_affine_change_of_code(self):
        test = self.test + self.test.new_tensor([0., 1.])
        def rotate(z):
            return torch.stack((-z[:, 1], z[:, 0]), 1)
        matrix = self.x.new_tensor([[3., 1.], [0., .25]])
        inverse = matrix.inverse()
        plain = inspect(model(decode=rotate), self.x, test)
        with torch.inference_mode():
            changed = inspect(model(lambda h: h@matrix, lambda z: rotate(z@inverse)),
                              self.x, test, block=1)
        for a, b in zip(plain, changed):
            self.assertNotAlmostEqual(a['slope_mean'], b['slope_mean'])
            for r in (a, b):
                self.assertEqual(r['angle_needed'], r['pairs'])
                self.assertEqual(r['separated'], r['pairs'])
                self.assertAlmostEqual(r['rho_mean'], math.sqrt(2.))
                self.assertAlmostEqual(r['cosine_mean'], 0.)
                self.assertAlmostEqual(r['gain_mean'], 1.)
                self.assertAlmostEqual(r['tangent_mean'], 1.)

    def test_worst_pair_indices_and_gain(self):
        net = model(decode=lambda z: z.square())
        for r in inspect(net, self.x, self.test, block=2):
            a = self.test if r['pair_type'] == 'test' else self.x
            i, j = r['worst_i'], r['worst_j']
            u, v = a[i], self.test[j]
            gain = abs(float(u[0]+v[0]))
            self.assertAlmostEqual(gain, r['worst_gain'])
            self.assertAlmostEqual(2*float(torch.maximum(u.abs(), v.abs()).max()),
                                   r['worst_tangent'])
            self.assertAlmostEqual(r['worst_rho'], r['rho_max'])


if __name__ == '__main__':
    unittest.main()
