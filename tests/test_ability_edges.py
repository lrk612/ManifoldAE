"""Small exact Lorenz handoff counts, without a model or training data."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from ability_edges import audit


def tensor(data):
    return torch.tensor(data,dtype=torch.float64)


class AbilityEdges(unittest.TestCase):
    def check_counts(self,result,**expected):
        self.assertTrue(all(type(v) is int for v in result.values()))
        self.assertEqual({k:result[k] for k in expected},expected)

    def test_old_edge_repaired_new_failure_and_real_switches(self):
        before = tensor([[[1,0],[0,1],[0,1],[1,0]]])
        after = tensor([[[0,1],[0,.5],[.5,0],[0,.6]]])
        error = tensor([[[.06,.05],[0,0],[0,0],[0,.09]]])
        r = audit(before,after,error)
        self.check_counts(r,frames=4,failed=1,new_failed=1,rescued=1,damaged=1,changed=3,
                          edges=2,owner=1,fixed_owner=1,fixed_rescued=1,fixed_damaged=1,
                          switches=2,dropped=1,kept=1,added=1,added_both_ok=1,added_owner=0,
                          failed_owner=1,both_ok=1,inside=1,inside_ok=1,aba=1,old_aba=0)

    def test_substitutes_independent_or_shared_between_endpoints(self):
        before = tensor([[[1,0,.5],[.4,1,.3]],
                         [[1,.7,.2],[.9,1,.2]],
                         [[1,.4,.1],[0,1,.2]]])
        # Only expert 2 can cover both ends in path 0. Path 1 needs two
        # substitutions, path 2 only one. No switch across trajectory joins.
        error = tensor([[[1,1,0],[1,1,0]],[[1,0,1],[0,1,1]],[[1,0,1],[1,0,1]]])
        r = audit(before,before,error)
        self.check_counts(r,frames=6,failed=5,second=4,candidate=3,any_ok=5,
                          edges=3,owner=3,e2=2,support=1,all=3,common=2,orig_pair=1,
                          distinct=5,point_second=4,point_any=5,switches=3,aba=0,
                          changed=0,rescued=0,damaged=0)

    def test_shared_endpoint_is_one_bad_frame_and_two_bad_edges(self):
        before = tensor([[[1,0],[0,1],[1,0]]])
        after = tensor([[[1,0],[1,0],[1,0]]])
        error = tensor([[[0,0],[0,1],[0,0]]])
        r = audit(before,after,error)
        self.check_counts(r,old_aba=1,aba=0,failed=1,distinct=1,owner=2,
                          fixed_rescued=2,rescued=1,dropped=2,switches=0,inside=0)

    def test_single_frame_ties_and_single_expert(self):
        logits = tensor([[[1,1,1]]])
        error = tensor([[[.1,.04,1]]])
        self.check_counts(audit(logits,logits,error),failed=1,second=1,edges=0,distinct=0)
        one = logits[:,:,:1]
        self.check_counts(audit(one,one,error[:,:,:1]),second=0,any_ok=0,frames=1)

    def test_invalid_inputs_never_count_as_success(self):
        x = tensor([[[0,1],[1,0]]])
        for error in (x[0],-x,x*float('nan'),x[:,:1]):
            with self.assertRaises(ValueError):
                audit(x,x,error)
        with self.assertRaises(ValueError):
            audit(x,x,x,tolerance=-1)


if __name__=='__main__':
    unittest.main()
