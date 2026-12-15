"""Check strict support widths against real gates and directional seam replay."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from drift_eval import cap,crossing,limit,matched,replay
    from handoff_split import MaxRefined


def model(slope):
    # Parent logits (0,16y). Parent zero is split into two children at x=0.
    parent = torch.nn.Linear(2,2,bias=False).double()
    with torch.no_grad():
        parent.weight.copy_(torch.tensor([[0.,0.],[0.,16.]]))
    net = torch.nn.Module()
    net.autoencoder = SimpleNamespace(encode=lambda x,t:x/t,decode=lambda h:h)
    net.moe = torch.nn.Module()
    net.moe.n_experts = 3
    net.moe.gate = MaxRefined(parent,torch.tensor([0]),torch.tensor([[slope,0.]]),
                              torch.zeros(1)).double()
    def shift(dx,dy):
        return lambda h:(h+h.new_tensor([dx,dy]),h)
    net.moe.experts = (shift(1/32,0),shift(0,-1/32),shift(1/16,0))
    return net


class DriftEval(unittest.TestCase):
    def test_strict_limits_ties_and_unattainable_budget(self):
        d = torch.tensor([[.5,.75,.25],[0.,0.,.25]])
        p = torch.tensor([[0.,1.,.25],[0.,.5,0.]])
        t = limit(d,p)
        torch.testing.assert_close(t,torch.tensor([[0.,0.,1.],[torch.inf,1.,torch.inf]]))
        self.assertIsNone(cap(t,1))
        self.assertEqual(cap(t,3),1.)
        self.assertEqual(int((t>cap(t,3)).sum()),2)  # Tied exits drop together.
        self.assertEqual(cap(t,4),.5)
        self.assertEqual(cap(t[:0],0),1.)
        self.assertEqual(cap(t[:1],0),1.)
        with self.assertRaises(ValueError):
            cap(t,-1)
        with self.assertRaises(ValueError):
            limit(d,-p)

    def test_copy_budget_counts_both_children_and_excludes_other_parent(self):
        center,wide = model(16.),model(8.)
        # The first pair lies on the child boundary. The second also shares parent one.
        q = torch.tensor([[0.,-.125],[0.,-.25],[-1/32,0.],[1/32,0.]],dtype=torch.double)
        k = torch.tensor([0,0])
        t = crossing(center,q,k)
        torch.testing.assert_close(t,q.new_tensor([[torch.inf,0.,torch.inf],[1.,0.,1.]]))
        values = q.new_tensor([[[-.125,-.125],[.125,-.125]],[[-.125,-.125],[-.125,.125]]])
        data = values,values.diff(dim=1).expand_as(values)
        bank = dict(center=center,center_fit=center,wide=wide,wide_fit=wide)
        rows = {(r['tag'],r['test']):r for r in matched(bank,q,k,data,1.)}
        self.assertEqual(len(rows),8)
        for stage,expected in [('fit',(1.,2,4)),('matched',(2.,1,2))]:
            r = rows['wide',stage]
            self.assertEqual(r['budget'],2)
            self.assertEqual((r['factor'],r['after'],r['copies']),expected)

    def test_either_exit_fails_but_projection_error_takes_priority(self):
        # First seam is between siblings, second crosses the original parents.
        p = torch.tensor([[0.,-.125],[-.125,0.]],dtype=torch.double)
        score = replay(model(16.),p,torch.tensor([[0,2],[0,1]]),1.)
        self.assertEqual(score(1.),dict(n=4,inaccurate=1,parent_exit=1,child_exit=1,failed=3,
                                        internal=2,internal_failed=2,internal_extra=1))
        for width in (0.,.5):
            self.assertEqual(score(width),dict(n=4,inaccurate=1,parent_exit=1,child_exit=0,failed=2,
                                               internal=2,internal_failed=1,internal_extra=0))


if __name__=='__main__':
    unittest.main()
