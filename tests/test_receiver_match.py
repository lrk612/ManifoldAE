"""Check control-edge assignment across receiver pairs and sparse frame IDs."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from receiver_match import match


def archive(edges):
    ids = torch.tensor(edges,dtype=torch.long)
    points = torch.arange(max(edges,default=-2)+2,dtype=torch.double)[:,None]
    scores = points.new_tensor([0.,-1.,-1.]).repeat(len(ids),5,1)
    return ids,points,scores,torch.zeros_like(scores)


class ReceiverMatchTests(unittest.TestCase):
    def test_empty_archive_and_exhausted_pool(self):
        for edges in ([],[0,1,2]):
            data = archive(edges)
            empty = data[0][:0]
            target = data[0][1:2]
            rows,ctrl,info = match(*data,target*0,target*0+1,target,empty)
            for v in (rows,ctrl):
                torch.testing.assert_close(v,empty)
            self.assertEqual(info['requested'],len(target))
            self.assertEqual((info['eligible'],info['matched'],info['coverage']),(0,0,0.))

    def test_exclude_both_ends_of_target_and_blocked_edges(self):
        # Target 1 excludes left IDs 0,1,2. The other conflict at 5 excludes 4,5,6.
        data = archive(list(range(7)))
        ids = data[0]
        rows,ctrl,info = match(*data,ids[:1],ids[1:2],ids[1:2],ids[5:6])
        self.assertEqual(info['eligible'],1)
        self.assertEqual((rows.tolist(),ctrl.tolist()),([0],[3]))

    def test_global_assignment_uses_each_control_once_across_pairs(self):
        data = archive([0,2,4,6,8])
        ids,_,s,_ = data
        # First row prefers edge 6 but the last row can use only 6.
        # Source 2 has no control even at edge 8 (exactly .5 out of support).
        s[0,:,2] = .1
        s[[1,2,3],:,1] = -.2
        s[4,:,2] = -.5
        source = torch.tensor([0,2,1])
        dest = torch.tensor([1,1,2])
        rows,ctrl,info = match(*data,source,dest,ids[[2,0,1]],ids[:0])
        self.assertEqual((rows.tolist(),ctrl.tolist()),([0,2],[8,6]))
        self.assertEqual((info['requested'],info['matched'],info['eligible']),(3,2,2))
        self.assertAlmostEqual(info['coverage'],2/3)
        self.assertAlmostEqual(info['cost_mae'],.4)

    def test_reversed_targets_match_worst_errors_not_row_positions(self):
        data = archive([1,5,8,11])
        ids,_,_,err = data
        err[0,-1,1] = err[2,0,1] = .08
        source = torch.tensor([0,0])
        rows,ctrl,info = match(*data,source,source+1,ids[:2].flip(0),ids[:0])
        self.assertEqual((rows.tolist(),ctrl.tolist()),([0,1],[11,8]))
        self.assertEqual((info['owner_match'],info['fit_match']),(2,2))
        self.assertEqual(info['dest_error_mae'],0.)
        with self.assertRaises(ValueError):
            match(*data,source,source+1,torch.tensor([1,3]),ids[:0])


if __name__=='__main__':
    unittest.main()
