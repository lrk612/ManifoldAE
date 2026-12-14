"""Routing margins and whole-pair acceptance for chart transfers."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import rank_route as route


class RankRouteTests(unittest.TestCase):
    def test_lead_uses_strongest_competitor_even_if_target_wins(self):
        s = torch.tensor([[2.,1.,3.],[4.,0.,1.]],requires_grad=True)
        lead = route.lead(s,torch.tensor([2,1]))
        torch.testing.assert_close(lead,s.new_tensor([1.,-4.]))
        lead.sum().backward()
        torch.testing.assert_close(s.grad,s.new_tensor([[-1.,0.,1.],[-1.,1.,0.]]))

    def test_single_unready_state_masks_the_entire_pair(self):
        labels = torch.tensor([1,1,1,0,0,0]*2)
        scores = torch.tensor([[0.,.25]]*12,requires_grad=True)
        err = torch.full((12,),.05)
        err[10] = .051
        loss = route.transfer(scores,err.requires_grad_(),labels)
        self.assertAlmostEqual(loss.item(),.55/2)
        loss.backward()
        expected = torch.zeros_like(scores)
        expected[:3] = scores.new_tensor([1.,-1.])/12
        expected[3:6] = -expected[:3]
        torch.testing.assert_close(scores.grad,expected)
        self.assertIsNone(err.grad)

    def test_no_penalty_above_training_margin(self):
        scores = torch.tensor([[0.,.56]]*6,requires_grad=True)
        loss = route.transfer(scores,torch.zeros(6),torch.ones(6,dtype=torch.long))
        loss.backward()
        self.assertEqual(loss.item(),0.)
        self.assertEqual(scores.grad.abs().sum().item(),0.)

    def test_audit_distinguishes_departure_target_margin_and_reconstruction(self):
        # The first edge must move to 1 and the second must stay with 0.
        bank = dict(pair=torch.arange(10).view(5,2),k=torch.zeros(5,dtype=torch.long),
                    j=torch.ones(5,dtype=torch.long))
        h = torch.tensor([[[0.,1.]]*3,[[1.,0.]]*3]*5)
        points = torch.zeros_like(h)
        points[0,0,0] = .05       # Ready exactly at the tolerance.
        points[3,1,0] = .06       # Clear assignment, poor reconstruction.
        h[4,1,1] = .5             # Counts as an exit but lacks strict clearance.
        h[6,2] = h.new_tensor([1.,0.])
        h[9,1] = h.new_tensor([0.,1.])
        net = SimpleNamespace(moe=SimpleNamespace(gate=lambda q:q),
                              autoencoder=SimpleNamespace(decode=lambda v:v))
        output = torch.zeros(30,2,2)
        with patch.object(route,'experts',return_value=(output,None)):
            stats = route.audit(net,points,h,bank,torch.arange(5),1.)
        self.assertEqual(stats,dict(n=5,ready=4,exited=4,target=3,clear=2,accepted=1))


if __name__=='__main__':
    unittest.main()
