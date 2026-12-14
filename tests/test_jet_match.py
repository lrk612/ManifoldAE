"""Check sparse edge labels and exact one-to-one matching on synthetic roots."""
from itertools import permutations,product
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from jet_match import compare,target


def roots(edges,times):
    return (torch.tensor(edges,dtype=torch.long).reshape(-1,2),
            torch.tensor(times,dtype=torch.double).reshape(-1,2))


class JetMatchTests(unittest.TestCase):
    def test_even_length_discards_tail_per_run_and_keeps_run_boundary(self):
        # Six frames give five fine edges but only two complete coarse edges.
        # Each of 4 and 9 is a dropped tail. Rows 3 and 5 map to different runs.
        pair,t = roots([[4,5],[5,3],[0,9],[0,1],[1,3],[6,12]],[[.2,.6]]*6)
        coarse,u = target(pair.int(),t,6,2)
        expected,v = roots([[1,2],[2,5]],[[.8,.1],[.6,.3]])
        torch.testing.assert_close(coarse,expected)
        torch.testing.assert_close(u,v)

    def test_all_fine_pairs_against_explicit_subsampling(self):
        for length,stride in product((2,5,7,8),(1,2)):
            fine = [(run,i) for run in range(3) for i in range(length-1)]
            frames = list(range(0,length,stride))
            coarse = [(run,a,b) for run in range(3) for a,b in zip(frames,frames[1:])]
            mapping = {(run,i):(row,i-a,b-a) for row,(run,a,b) in enumerate(coarse)
                       for i in range(a,b)}
            pairs = list(product(range(len(fine)),repeat=2))
            expected,times = [],[]
            for i,j in pairs:
                if fine[i] not in mapping or fine[j] not in mapping:
                    continue
                (r,a,b),(s,c,d) = coarse[mapping[fine[i]][0]],coarse[mapping[fine[j]][0]]
                if r==s and {a,b}&{c,d}:
                    continue
                rows = []
                for index,u in [(i,.25),(j,.75)]:
                    row,start,width = mapping[fine[index]]
                    rows.append((row,(start+u)/width))
                ij,uv = zip(*sorted(rows))
                expected.append(ij)
                times.append(uv)
            actual = target(*roots(pairs,[[.25,.75]]*len(pairs)),length,stride)
            torch.testing.assert_close(actual,roots(expected,times))

    def test_pair_counts_and_time_reversal_do_not_reuse_predictions(self):
        ref = roots([[2,8],[8,2],[0,4],[1,5]],[[.3,.7],[.71,.31],[.2,.8],[.6,.7]])
        trial = roots([[8,2],[4,0],[1,6],[6,1]],[[.7,.3],[.901,.2],[.6,.7],[.7,.6]])
        self.assertEqual(compare(ref,trial),dict(gold=3,estimated=3,matched=2,
                                                 roots=4,predicted=4,close=1))
        empty = roots([],[])
        self.assertEqual(compare(empty,ref),dict(gold=0,estimated=3,matched=0,
                                                 roots=0,predicted=4,close=0))

    def test_maximum_matching_beats_nearest_and_includes_threshold(self):
        # First root can take either candidate but the second needs the nearer one.
        ref = roots([[1,5]]*2,[[.3,.6],[.22,.6]])
        trial = roots([[1,5]]*2,[[.29,.6],[.4,.5]])
        self.assertEqual(compare(ref,trial)['close'],2)
        trial[1][1,0] += 1.e-8
        self.assertEqual(compare(ref,trial)['close'],1)

    def test_random_small_groups_match_exhaustive_assignments(self):
        rng = torch.Generator().manual_seed(621)
        for m,n in product(range(1,6),repeat=2):
            a,b = [.3+.35*torch.rand(k,2,generator=rng,dtype=torch.double) for k in (m,n)]
            small,large = (a,b) if m<=n else (b,a)
            ok = (small[:,None]-large).abs().amax(2)<=.1
            expected = max(sum(int(ok[i,j]) for i,j in enumerate(choice))
                           for choice in permutations(range(len(large)),len(small)))
            edge = torch.tensor([[3,7]])
            counts = compare((edge.expand(m,2),a),(edge.expand(n,2),b))
            self.assertEqual(counts['close'],expected)


if __name__=='__main__':
    unittest.main()
