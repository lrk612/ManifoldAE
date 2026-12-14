"""Check validation of grouped coverage and independent crossing diagnostics."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from patch_plan_report import DECODERS,lower,plans


class PlanReportTest(unittest.TestCase):
    def setUp(self):
        self.assignment = dict(edges='7',dropped='3',no_candidate='1',covered='4',
                               coverage_optimal='1',optimal='1')
        self.splits = [dict(tag=t,parts=str(n),parents='7',covered=str(7-d),dropped=str(d),
                            upper=str(7-d),forced='0',optimal='1')
                       for t,counts in [('bounded',[3,2,2,1]),('unbounded',[2,1,0,0])]
                       for n,d in zip([1,4,16,0],counts)]
        self.data = [dict(tag=t,split='x',roots='10',bad='3',uncovered='1',forced='2',
                          lost='0',rescued='0',point_max='.1',pair_max='.2',pair_p95='.1')
                     for t in DECODERS]

    def test_grouped(self):
        plans(self.assignment,self.splits)
        for index,value in [(2,3),(3,3),(4,4),(7,1)]:
            invalid = self.splits.copy()
            invalid[index] = dict(invalid[index],dropped=str(value),covered=str(7-value),upper=str(7-value))
            with self.assertRaises(ValueError):
                plans(self.assignment,invalid)

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            plans(self.assignment,self.splits[:-1])
        with self.assertRaises(ValueError):
            plans(dict(self.assignment,coverage_optimal='0'),self.splits)

    def test_paired(self):
        lower(self.data,['x'],{'x':10})
        for key,value in [('pair_max','nan'),('pair_max','.04'),('uncovered','2'),
                          ('lost','1'),('rescued','1'),('roots','9')]:
            invalid = self.data.copy()
            invalid[1] = dict(invalid[1],**{key:value})
            with self.assertRaises(ValueError):
                lower(invalid,['x'],{'x':10})
