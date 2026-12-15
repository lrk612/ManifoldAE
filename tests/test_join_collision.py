"""Checks for candidate denominators and nonlinear chart intersections."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from join_collision import brackets, intersections, scan
    from join_witness import choose, plane
    from verify import encode


class Backbone(nn.Module):
    def encode(self,x,t):
        return x/t


class SampleChart(nn.Module):
    def __init__(self):
        super().__init__()
        self.autoencoder = Backbone()
        self.moe = nn.Module()
        self.moe.gate = nn.Linear(3,2)
        self.moe.gate.weight.data.zero_()
        self.moe.gate.bias.data.copy_(torch.tensor([1.,-1.]))
        expert = nn.Module()
        expert.encoder = nn.Linear(3,2,bias=False)
        expert.encoder.weight.data.copy_(torch.eye(2,3))
        self.moe.experts = nn.ModuleList([expert,expert])


class TestJoinCollision(unittest.TestCase):
    def test_witness_needs_same_owner_and_same_root_in_both_solvers(self):
        case = dict(arm='difference',dense_valid='1',restart_valid='1',dense_both_top='1',
                    restart_both_top='1',dense_u='.3',restart_u='.3',dense_v='.6',
                    restart_v='.6',restart_distance='.15')
        others = [dict(case,dense_both_top='0',restart_distance='1'),
                  dict(case,restart_u='.31',restart_distance='.9')]
        with patch.dict(choose.__globals__,rows=lambda _:others):
            with self.assertRaises(ValueError):
                choose(['case'])
            others.append(case)
            self.assertEqual(choose(['case']),case)

    def test_witness_plane_preserves_root_distance(self):
        x = torch.tensor([[[2.,0.,1.],[2.,0.,0.],[3.,1.,0.]],
                          [[3.,1.,3.],[2.,0.,0.],[4.,0.,1.]]],dtype=torch.double)
        mid,axis = plane(x)
        p = (x[:,0]-mid)@axis
        torch.testing.assert_close(axis.T@axis,torch.eye(2,dtype=x.dtype))
        torch.testing.assert_close(p[:,0],torch.zeros(2,dtype=x.dtype))
        torch.testing.assert_close(p[1,1]-p[0,1],(x[1,0]-x[0,0]).norm())

    def test_nonlinear_search_excludes_incident_segments_and_track_boundaries(self):
        # The two projected paths meet at (0,0) at two different heights.
        tracks = torch.tensor([[[-1.,-1.,0.],[1.,1.,0.],[2.,2.,0.]],
                               [[-1.,1.,3.],[1.,-1.,3.],[2.,-2.,3.]]],dtype=torch.double)
        net = SampleChart().double()
        a,b = list(scan([('start',net)],tracks,1.))
        self.assertEqual((a['points'],a['segments'],a['pairs']),(6,4,4))
        self.assertEqual((a['chords'],a['hermite'],a['top']),(1,1,1))
        self.assertEqual((a['first'],a['second']),(0,3))
        self.assertAlmostEqual(a['distance'],3.)
        self.assertEqual((b['segments'],b['pairs'],b['chords'],b['hermite']),(0,0,0,0))
        tracks[1,:,2] = 0.
        same = next(scan([('start',net)],tracks,1.))
        self.assertEqual((same['chords'],same['hermite']),(1,0))

    def test_same_pair_screening_in_different_blocks(self):
        ids = torch.tensor([0,1,2,4,6])
        z = torch.tensor([[-1.,-1.],[1.,1.],[-1.,1.],[1.,-1.],
                          [1.,1.],[1.,2.],[0.,0.],[0.,0.]])
        for block in (1,2,32):
            hit, = list(brackets(ids,z,4,block))
            self.assertEqual(hit[0].tolist(),[[0,2]])
            self.assertEqual(hit[1].tolist(),[[.5,.5]])

    def test_outside_expert_is_not_a_contact(self):
        tracks = torch.tensor([[[-1.,0.,2.],[1.,0.,2.]],
                               [[0.,1.,0.],[0.,-1.,0.]]],dtype=torch.double)
        net = SampleChart().double().requires_grad_(False)
        h = encode(net,tracks.flatten(0,1))
        row = intersections(net,1,h,tracks,torch.tensor([0,2]),1.)
        self.assertEqual((row['chords'],row['hermite']),(1,0))
