"""Controlled paths for switch visibility, overlap and projection tails."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import bridge_path as bridge


def track(values):
    return torch.tensor(values,dtype=torch.float64)[:,None].expand(-1,64)


def exact(p):
    u = p[:,0]
    return torch.stack((-u,u),1),p[:,None].expand(-1,2,-1)


class TestBridgePath(unittest.TestCase):
    def test_full_endpoint_and_subgrid_width(self):
        def model(p):
            s,y = exact(p)
            # Both branches agree at the tie but fail outside a narrow band.
            return s,y+2*p[:,None].abs()

        summary,edges = bridge.inspect(track([-1.,1.]),model,2.,[.03,.04])
        self.assertEqual(summary['switches'],1)
        self.assertEqual(summary['both_ok'],0)
        self.assertEqual(len(edges),2)
        for r in edges:
            self.assertAlmostEqual(r['arc_delta'],0.)
            self.assertAlmostEqual(r['endpoint_error'],(4**2+.04**2)**.5)
            self.assertAlmostEqual(r['tie_t'],.5)
            self.assertAlmostEqual(r['width'],.0125,places=5)
            self.assertEqual(r['tie_fail'],0)
            self.assertEqual(r['tie_gap'],0.)
        _,edges = bridge.inspect(track([-1.,1.]),exact,1.,[.08,0.])
        self.assertEqual(edges[0]['owner_fail'],1)
        self.assertEqual(edges[0]['endpoint_in_band'],0)
        self.assertAlmostEqual(edges[0]['width'],.25,places=5)

    def test_wrong_even_at_tie(self):
        def wrong(p):
            s,y = exact(p)
            return s,y+p.new_tensor([.06,.07])[None,:,None]

        stats,edges = bridge.inspect(track([-.2,.4]),wrong,1.,[0.,0.])
        self.assertEqual(stats['hermite_tie_fail'],1)
        self.assertAlmostEqual(stats['line_tie_gap_max'],.01)
        self.assertAlmostEqual(edges[0]['tie_error'],.07)
        self.assertAlmostEqual(edges[0]['tie_t'],1/3)
        self.assertAlmostEqual(edges[0]['endpoint_gap'],.01)
        self.assertEqual(edges[0]['fail_in_band'],1)
        self.assertEqual(edges[0]['width'],0.)

    def test_intervening_and_hidden_experts(self):
        def model(p):
            s,y = exact(p)
            return torch.cat((s,p.new_full((len(p),1),.25)),1),p[:,None].expand(-1,3,-1)

        stats,edges = bridge.inspect(track([-1.,1.]),model,1.,[0.,0.])
        self.assertEqual(stats['line_changes'],2)
        self.assertEqual(stats['hermite_false_handoff'],1)
        self.assertEqual(stats['line_third'],1)
        self.assertEqual(stats['line_unresolved'],0)
        self.assertIsNone(edges[0]['tie_t'])

        def narrow(p):
            s,_ = exact(p-.01)
            return torch.cat((s,p.new_full((len(p),1),.001)),1),p[:,None].expand(-1,3,-1)

        stats,edges = bridge.inspect(track([-1.,1.]),narrow,1.,[0.,0.])
        self.assertEqual(stats['line_changes'],1)
        self.assertEqual(stats['line_unresolved'],1)
        self.assertEqual(stats['line_third'],1)
        self.assertIsNone(edges[0]['tie_error'])
        self.assertIsNone(edges[0]['width'])

    def test_repeated_switches_and_discontinuity(self):
        def alternating(p):
            x = (p-.14)*(p-.31)*(p-.77)
            s,y = exact(x)
            return s,y-x[:,None]+p[:,None]

        stats,edges = bridge.inspect(track([0.,1.]),alternating,1.,[0.,0.])
        self.assertEqual(stats['line_changes'],3)
        self.assertEqual(stats['line_third'],0)
        self.assertEqual(stats['line_false_handoff'],0)
        self.assertIsNone(edges[0]['tie_t'])

        def step(p):
            s,_ = exact((p-.02).sign())
            return s,p[:,None].expand(-1,2,-1)

        stats,edges = bridge.inspect(track([-1.,1.]),step,1.,[0.,0.])
        self.assertEqual(stats['hermite_unresolved'],1)
        self.assertIsNone(stats['hermite_tie_gap_max'])

    def test_one_sided_cubic_and_no_switches(self):
        x = track([-2.,1.,2.,-2.])
        y = bridge._point(x,torch.tensor([0,2]),x.new_tensor([.5,.5]),'hermite')
        torch.testing.assert_close(y,track([-.375,.3125]))
        summary,edges = bridge.inspect(x,exact,1.,x.new_zeros(len(x)))
        self.assertEqual(summary['switches'],2)
        self.assertEqual(len(edges),4)
        self.assertGreater(summary['arc_delta_max'],.2)
        summary,edges = bridge.inspect(x[1:3],exact,1.,[0.,0.])
        self.assertEqual(edges,[])
        self.assertEqual(summary['switches'],0)
        self.assertIsNone(summary['line_width_min'])
        with self.assertRaises(ValueError):
            bridge.inspect(x,exact,1.,[0.,0.])
