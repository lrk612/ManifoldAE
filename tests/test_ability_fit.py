"""CPU checks for gate supervision and held-out coverage diagnostics."""
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from ability_fit import ARMS, evidence, objective, targets, train_gate
    from ability_flow import coverage, fragments, matched_margin, observe
    from ability_pair import count
    from ability_bridge import crossing, assignments
    from pilot import MoE_BottleneckNet


def tensor(data):
    return torch.tensor(data,dtype=torch.double)


class AbilityFit(unittest.TestCase):
    def test_graph_assignments(self):
        owner = torch.tensor([1,1,0,2])
        edges = crossing(owner,torch.tensor([[1],[2],[1],[2]]))
        self.assertEqual(edges.tolist(),[[1,2],[2,3]])
        own,k = assignments(edges,owner,False)
        dual,j = assignments(edges,owner,True)
        self.assertEqual(own.tolist(),[[1,1],[2,2],[2,2],[3,3]])
        self.assertEqual(dual.tolist(),[[1,2],[2,3],[2,1],[3,2]])
        self.assertTrue(torch.equal(k,j) and torch.equal(k,owner[dual[:,0]]))
        with self.assertRaises(ValueError):
            crossing(owner,torch.arange(4)[:,None])

    def test_pair_failures_with_zero_one_or_multiple_valid_experts(self):
        errors = tensor([[1,1,1],[0,1,1],[1,0,0],[0,0,1],[0,1,1]])
        pairs = torch.tensor([[0,1]]*5)
        mask = torch.tensor([True,True,True,True,False])
        self.assertEqual(count(errors,pairs,mask),
                         dict(total=4,fail=3,none=1,one=1,multiple=1))

    def test_trigger_includes_margin_and_allows_rescue_outside_it(self):
        score = tensor([[0,-.5,-3],[0,-.501,-3],[0,-1,-2]])
        err = tensor([[.05,.1,0],[.05,.1,0],[.1,.2,0]])
        quality,needs,valid = targets(score,err,None,.05,'set')
        self.assertEqual(valid.tolist(),[True]*3)
        self.assertEqual(needs.tolist(),[True,False,True])
        torch.testing.assert_close(quality.exp(),tensor([[1,0,1],[1,0,1],[0,0,1]]))

    def test_set_rewards_total_mass_without_preserving_old_ratios(self):
        prior = tensor([[.45,.225,.325]])
        prob = tensor([[.125,.625,.25]])
        error = tensor([[0,.05,.1]])
        for arm in ('point','set'):
            target,needs,_ = targets(prior.log(),error,None,.05,arm)
            score = prob.log().requires_grad_()
            loss = objective(score,prior,target,needs,arm)
            loss.backward()
            if arm=='set':
                self.assertAlmostEqual(loss.item(),-math.log(.75))
                desired = tensor([[1/6,5/6,0]])
            else:
                desired = tensor([[2/3,1/3,0]])
                torch.testing.assert_close(target,desired)
            torch.testing.assert_close(score.grad,prob-desired)

    def test_no_usable_expert_anchors_prior_with_finite_gradients(self):
        prior = tensor([[.75,.25]]).repeat(9,1)
        error = tensor([[.051,.08]]).repeat(9,1)
        nbr = torch.arange(9).expand(9,-1)[~torch.eye(9,dtype=torch.bool)].view(9,8)
        for arm in ARMS:
            target,needs,valid = targets(prior.log(),error,nbr,.05,arm)
            self.assertFalse(needs.any() or valid.any())
            score = torch.zeros_like(prior,requires_grad=True)
            loss = objective(score,prior,target,needs,arm)
            self.assertAlmostEqual(loss.item(),math.log(2))
            loss.backward()
            torch.testing.assert_close(score.grad,(.5-prior)/9)

    def test_local_ignores_one_outlier_per_expert_but_not_two(self):
        score = torch.zeros(9,3,dtype=torch.double)
        err = torch.zeros_like(score)
        err[0,2] = .06
        err[1,0],err[2,1],err[5,1] = 99.,99.,.1
        nbr = torch.arange(1,9).expand(9,-1)
        target,needs,_ = targets(score,err,nbr,.05,'local')
        torch.testing.assert_close(target[0].exp(),tensor([1,.2,0]))
        logits = score[:1].requires_grad_()
        loss = objective(logits,score[:1].softmax(1),target[:1],needs[:1],'local')
        loss.backward()
        torch.testing.assert_close(logits.grad,tensor([[-.5,1/6,1/3]]))

    def test_inactive_constraint_preserves_weights_then_only_gate_updates(self):
        torch.manual_seed(6)
        net = MoE_BottleneckNet(64,intrinsic_dim=1,n_experts=3).eval()
        x = torch.randn(32,64)
        h,score,err = evidence(net,x)
        initial = {k:v.clone() for k,v in net.state_dict().items()}
        info = train_gate(net,x,11,'set',float(err.max())+1,steps=6,batch=8)
        self.assertEqual(info['steps'],0)
        self.assertEqual(info['old'],info['new'])
        self.assertTrue(all(torch.equal(v,initial[k]) for k,v in net.state_dict().items()))
        # Give each point exactly one usable expert other than the current winner.
        bad = torch.ones_like(err).scatter_(1,(score.argmax(1,keepdim=True)+1)%3,0.)
        with patch('ability_fit.evidence',return_value=(h,score,bad)):
            info = train_gate(net,x,11,'set',.05,steps=6,batch=8)
        self.assertEqual(info['target_n'],len(x))
        self.assertNotEqual(info['old'],info['new'])
        for k,v in net.state_dict().items():
            if not k.startswith('moe.gate.'):
                self.assertTrue(torch.equal(v,initial[k]),k)


class AbilityFlow(unittest.TestCase):
    def test_margin_matches_extra_assignments_across_all_rows(self):
        before = tensor([[0,-.5,-.3],[0,-1,-2]])
        after = tensor([[0,-6,-4],[0,-2,-1]])
        self.assertEqual(matched_margin(before,after),3.)
        self.assertEqual(matched_margin(after,before),0.)
        self.assertEqual(matched_margin(before*0,after),6.)
        self.assertEqual(matched_margin(before,after*0),0.)

    def test_distinguish_bad_assignments_from_uncovered_points(self):
        score = tensor([[1,.5,.5],[0,.5,-2],[1,0,0]])
        err = tensor([[.08,.05,0],[.06,.07,0],[0,.99,.99]])
        self.assertEqual(coverage(score,err,.5),
                         dict(width=.5,extra=3,bad=3,uncovered=1,double=2,double_ok=1,worst=.08))

    def test_graph_fragments_distinguish_owner_ties_and_support(self):
        x = torch.arange(42,dtype=torch.double)[:,None]
        count = fragments(torch.cat((x,x+1000)))
        score = torch.zeros(84,2,dtype=torch.double)
        score[42:,1] = -1
        stats = count(score)
        self.assertEqual((stats['owner_active'],stats['support_active']),(1,2))
        for k in (8,40):
            self.assertEqual(stats[f'owner_parts{k}'],2)
            self.assertEqual(stats[f'owner_tail{k}'],42)
            self.assertEqual(stats[f'support_parts{k}'],3)

    def test_heldout_errors_use_training_radius_across_batches(self):
        torch.manual_seed(4)
        net = MoE_BottleneckNet(64,intrinsic_dim=1,n_experts=2).eval()
        x = torch.randn(513,64)
        radius = (x-x.mean(0)).square().sum(1).mean().sqrt()
        h,s,e = evidence(net,x)
        actual = observe(net,x,2*radius)
        for got,want in zip(actual,(h,s,e/2)):
            torch.testing.assert_close(got,want)


if __name__=='__main__':
    unittest.main()
