"""Properties of the data-only split rule and neural child gate."""
import unittest
from pathlib import Path
import sys
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from sector_split import conflicts,expand
    from pilot import MoE_BottleneckNet
    from sector_split_eval import check_gate


class TestSectorSplit(unittest.TestCase):
    def test_long_collapsed_pairs_and_distinct_decoded_neighbors(self):
        # Keep all distances away from the floating-point threshold of 0.10.
        x = torch.tensor([[0.],[.08],[.17],[.25]],dtype=torch.double)
        self.assertEqual(conflicts(x,x,1.).numel(),0)
        pairs = conflicts(x,x*0.,1.)
        self.assertEqual(pairs.T.tolist(),[[0,2],[0,3],[1,3]])
        torch.testing.assert_close(conflicts(2*x,0*x,4.),pairs)

    def test_child_maxima_are_parent_scores_even_when_fully_tied(self):
        torch.manual_seed(11)
        model = MoE_BottleneckNet(64,intrinsic_dim=2,n_experts=5).eval().double()
        h = torch.randn(150,64,dtype=torch.double)
        base = model.moe.gate(h)
        expand(model,[3,0])
        gate = model.moe.gate
        self.assertEqual(gate.parents.tolist(),[0,1,2,3,4,3,0])
        self.assertEqual(model.moe.n_experts,7)
        check_gate(base,gate(h),gate.parents)
        gate.head[-1].weight.data.zero_()
        gate.head[-1].bias.data.zero_()
        check_gate(base,gate(h),gate.parents)
        self.assertIsNot(model.moe.experts[0],model.moe.experts[6])
        values,probs = model.moe.expert_outputs(h)
        self.assertEqual(values.shape,(150,7,64))
        torch.testing.assert_close(probs.sum(1),torch.ones(150,dtype=h.dtype))

    def test_expansion_is_conditional(self):
        model = MoE_BottleneckNet(64,intrinsic_dim=1,n_experts=4)
        gate = model.moe.gate
        expand(model,[])
        self.assertIs(gate,model.moe.gate)
        with self.assertRaises(ValueError):
            expand(model,[1,1])
        with self.assertRaises(ValueError):
            expand(model,[4])
        self.assertEqual(len(model.moe.experts),4)
