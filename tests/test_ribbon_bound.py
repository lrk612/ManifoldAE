"""Brute force checks for the one-witness upper bound on chart score changes."""
from itertools import product
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from ribbon_bound import possible,upper,summary
    from ribbon_limit import residual


class RibbonBoundTests(unittest.TestCase):
    def test_single_witness_and_empty_population(self):
        p = torch.tensor([[.9,.4],[.2,.1]])
        q = torch.tensor([[.3,.7],[.1,.2]])
        b = torch.tensor([.1])
        self.assertAlmostEqual(float(upper((p,q),(p[:1],q[:1],b))[0]),.1)
        torch.testing.assert_close(upper((p,q),(p[:0],q[:0],b[:0])),(p+q).sum(1))
        # A loose constraint must not weaken the original coefficient box bound.
        torch.testing.assert_close(upper((p,q),(p[:1],q[:1],b+20)),(p+q).sum(1))

    def test_all_compliant_vertices_are_admitted(self):
        gen = torch.Generator().manual_seed(15)
        def rand(*shape):
            return torch.rand(*shape,generator=gen,dtype=torch.double)
        s,A,U = rand(20,3),rand(20,2),rand(20,3)
        k = s.argmax(1)
        a = torch.tensor([0,1,2,2,1,0])
        b = torch.tensor([1,2,0,1,0,2])
        walls = rand(6,2),a,b,rand(6),rand(6),rand(6)
        first,last = possible(s,k,A,U,[walls])
        self.assertFalse((last&~first).any())
        hits = 0
        for rows in product((-1.,0.,1.),repeat=6):
            V = s.new_tensor(rows).view(2,3)
            if (residual(walls,V)>0).any():
                continue
            out = s+U*(A@V)
            winners = out>=out.gather(1,k[:,None])+.5
            hits += int(winners.sum())
            self.assertFalse((winners&~last).any())
        self.assertGreater(hits,5)

    def test_either_side_suffices_but_accuracy_needs_both(self):
        scores = torch.zeros(6,2)
        k = torch.zeros(6,dtype=torch.long)
        A = torch.tensor([[1.,0.],[1.,0.],[1.,0.],[0.,1.],[0.,1.],[0.,1.]])
        gain = torch.ones_like(scores)
        err = torch.zeros_like(scores)
        err[-1] = .06
        walls = A[:1],k[:1]+1,k[:1],gain[:1,0],gain[:1,1],torch.tensor([.08])
        items = summary(scores,k,A,gain,err,[walls])
        self.assertEqual(items[0]['blocked'],0)
        self.assertEqual(items[1]['blocked'],1)
        self.assertEqual(items[1]['no_handoff'],2)


if __name__=='__main__':
    unittest.main()
