"""Exact small examples for the time-ordered Lorenz gate audit."""
from itertools import combinations
from math import nextafter
from pathlib import Path
from random import Random
import sys
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from slope_match import match


def event(frame,src=0,dst=1,path=0):
    return dict(frame=frame,src=src,dst=dst,path=path)


class TestSlopeMatch(unittest.TestCase):
    def test_missing_reversed_and_different_paths(self):
        a = [event(1),event(2),event(3),event(1,path=2),event(3,path=3)]
        b = [event(1,1,0),event(2),event(3,path=1),event(1,path=2),event(3,path=4)]
        self.assertEqual(match(a,b),[(1,1),(3,3)])
        self.assertEqual(match(a,[]),[])
        self.assertEqual(match([],b),[])

    def test_repeats_and_non_greedy_alignment(self):
        # Nearest to the first event is also the only possible second match.
        a = [event(1),event(1.75)]
        b = [event(.1),event(1.05)]
        self.assertEqual(match(a,b),[(0,0),(1,1)])
        self.assertEqual(match(a,[event(1.6)]),[(1,0)])
        self.assertEqual(match([event(1)]*3,[event(1)]*2),[(0,0),(1,1)])
        self.assertEqual(match([event(1)],[event(.5),event(1.5)]),[(0,0)])

    def test_different_expert_pairs_cannot_cross(self):
        a = [event(0),event(.25,1,2),event(.5,2,3)]
        b = [event(.125,1,2),event(.875),event(1.5,2,3)]
        self.assertEqual(match(a,b),[(1,0),(2,2)])

    def test_closed_frame_tolerance(self):
        self.assertEqual(match([event(2)],[event(1)]),[(0,0)])
        self.assertEqual(match([event(2)],[event(3)]),[(0,0)])
        self.assertEqual(match([event(2)],[event(nextafter(3.,4.))]),[])
        self.assertEqual(match([event(2)],[event(2.125)],.125),[(0,0)])
        self.assertEqual(match([event(2)],[event(2.125)],0.),[])
        with self.assertRaises(ValueError):
            match([],[],-1)
        with self.assertRaises(ValueError):
            match([event(2),event(1)],[])

    def test_compare_to_exhaustive_subsequences(self):
        rng = Random(11)
        for _ in range(35):
            def sequence():
                return [event(t/4,0,rng.choice((1,2))) for t in sorted(rng.choices(range(12),k=5))]
            a,b = sequence(),sequence()
            def score(pairs):
                return len(pairs),-sum(abs(a[i]['frame']-b[j]['frame']) for i,j in pairs)
            def eligible(i,j):
                return a[i]['dst']==b[j]['dst'] and abs(a[i]['frame']-b[j]['frame'])<=1.
            best = max(score(list(zip(x,y))) for k in range(6)
                       for x in combinations(range(5),k) for y in combinations(range(5),k)
                       if all(eligible(i,j) for i,j in zip(x,y)))
            pairs = match(a,b)
            self.assertTrue(all(eligible(i,j) for i,j in pairs))
            self.assertTrue(all(i<u and j<v for (i,j),(u,v) in zip(pairs,pairs[1:])))
            self.assertEqual(score(pairs),best)
