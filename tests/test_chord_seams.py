"""Check Hermite seam strata, matched switch identities and cancellation."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from chart_boundary import probe
    from chord_seams import partition
    from cross_flow_eval import trajectory


def model(offset,parents=None):
    def gate(h):
        x,y = h.T
        return torch.stack((-x,x,y),1)
    if parents is not None:
        gate.parents = torch.tensor(parents)
    def right(h):
        x,y = h.T
        return torch.stack((x+offset(x),y),1),h
    experts = [lambda h:(h,h),right,lambda h:(h,h)]
    def outputs(h):
        return torch.stack([f(h)[0] for f in experts],1),gate(h).softmax(1)
    base = SimpleNamespace(encode=lambda x,t:x/t,decode=lambda f:f)
    moe = SimpleNamespace(gate=gate,experts=experts,expert_outputs=outputs)
    return SimpleNamespace(autoencoder=base,moe=moe)


def audit(net,paths,radius=1.):
    _,edges = trajectory(net,paths,radius)
    rows = partition(net,paths,radius,edges)
    return {(r['group'],r['domain']):r for r in rows}


class TestChordSeams(unittest.TestCase):
    def test_consistent_with_hermite_and_actual_switches(self):
        paths = torch.tensor([[[-.20,-1.],[.05,-1.]],
                              [[-.25,-1.],[.05,-1.]],
                              [[-.40,.25],[.40,.25]],
                              [[-.40,.25],[-.10,.25]]],dtype=torch.double)
        net = model(lambda x:.4*x,[0,0,2])
        groups = audit(net,paths,2.)
        self.assertEqual(len(groups),9)
        ref, = [r for r in probe({'base':net},paths,math.sqrt(2)/2.) if r['policy']=='hermite']
        total = groups['all','all']
        for k in ('switches','valid','interrupted','fail','fail_inside','tie_fail','tie_only',
                  'both_failed','interrupted_fail','endpoint_only','tie_side_max','tie_gap_p95',
                  'velocity_gap_max','velocity_error_p95'):
            self.assertAlmostEqual(total[k],ref[k])
        self.assertEqual(total['switches'],4)
        self.assertEqual(groups['all','inside']['switches'],ref['inside'])
        self.assertEqual(groups['child','inside']['switches'],1)
        self.assertEqual(groups['child','outside']['switches'],2)
        self.assertEqual(groups['parent','all']['switches'],1)
        self.assertEqual(groups['child','all']['interrupted'],1)
        for r in groups.values():
            self.assertEqual(list(r),list(total))
            self.assertTrue(all(type(v) in (str,int,float) for v in r.values()))
            self.assertTrue(all(math.isfinite(v) for v in r.values() if type(v)==float))

    def test_opposite_endpoint_derivatives_cancel_even_with_interior_error(self):
        paths = torch.tensor([[[-1.,-2.],[1.,-2.]]],dtype=torch.double)
        net = model(lambda x:.16*(1-x.square()))
        groups = audit(net,paths,2.)
        row = groups['parent','all']
        self.assertEqual((row['opposed'],row['cancelled'],row['tie_only']),(1,1,1))
        self.assertEqual(row['fail'],0)
        self.assertAlmostEqual(row['secant_max'],0.)
        self.assertAlmostEqual(row['variation_max'],.16)
        self.assertAlmostEqual(row['c1_max'],.32)
        self.assertAlmostEqual(row['c1_left_margin'],2.)
        self.assertAlmostEqual(row['c1_tie_side'],.08)
        self.assertAlmostEqual(row['c1_velocity_gap'],0.)
        linear = audit(model(lambda x:.4*x),paths)['all','all']
        self.assertEqual((linear['opposed'],linear['cancelled']),(0,0))
        self.assertAlmostEqual(linear['secant_max'],linear['variation_max'])

    def test_interruption_and_no_switch_leave_empty_metrics(self):
        paths = torch.tensor([[[-.4,.25],[.4,.25]]],dtype=torch.double)
        net = model(lambda x:x*.4)
        row = audit(net,paths)['all','all']
        self.assertEqual((row['valid'],row['interrupted']),(0,1))
        self.assertEqual(row['c1_velocity_gap'],'')
        self.assertEqual(row['velocity_gap_path'],'')
        groups = audit(net,paths.abs())
        for empty in groups.values():
            self.assertEqual(list(row),list(empty))
            self.assertEqual((empty['switches'],empty['fail'],empty['cancelled']),(0,0,0))
            self.assertEqual((empty['c1_max'],empty['tie_side_max'],empty['switch_digest']),('','',''))

    def test_detect_mismatched_order_and_preserve_parent_digest(self):
        paths = torch.tensor([[[-.40,-1.],[.40,-1.],[-.40,-1.]]],dtype=torch.double)
        net = model(lambda x:0*x)
        _,edges = trajectory(net,paths,1.)
        with self.assertRaises(ValueError):
            partition(net,paths,1.,edges[::-1])
        groups = audit(net,paths)
        self.assertEqual(groups['all','all']['switch_digest'],groups['parent','all']['switch_digest'])
        split = audit(model(lambda x:0*x,[0,0,2]),paths)
        self.assertNotEqual(groups['all','all']['switch_digest'],split['all','all']['switch_digest'])
        self.assertEqual(split['child','all']['switches'],2)
