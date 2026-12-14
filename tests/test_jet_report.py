"""Corruption checks for paired derivative and sampling records."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import jet_report as report


class JetTables(unittest.TestCase):
    def test_held_planes_preserve_site_identity_and_operator_bound(self):
        tags = (*report.MAIN,*report.PLANE[1:])
        data = [dict(tag=t,split='standard',points='656',support='659',n='655',
                     certified='630',lost='0',rescued='0',share='0.75',
                     maximum='2.0',along='0.3',across='0.4',worst='0.48') for t in tags]
        self.assertEqual(report.directions(data,['standard']),data)
        for key,bad in [('n','654'),('share','nan'),('worst','.51'),('worst','.39'),
                        ('maximum','.88'),('lost','1'),('certified','629')]:
            trial = [*data[:-1],dict(data[-1],**{key:bad})]
            with self.assertRaises(ValueError):
                report.directions(trial,['standard'])

    def test_corrupted_cloud_neighborhood(self):
        data = [dict(tag=t,expert='0',points='100',valid='95',rms='.02',share='.8',
                     d='2',updated='.03',change='.025') for t in report.CLOUD[1:]]
        self.assertEqual(report.fitted(data,1),data)
        for key,bad in [('valid','101'),('rms','.023'),('share','1'),('d','3'),('change','nan')]:
            with self.assertRaises(ValueError):
                report.fitted([*data[:-1],dict(data[-1],**{key:bad})],1)

    def test_compare_line_to_identical_baseline(self):
        base = dict(tag='base',split='test',support='35')
        block = [base,dict(base,tag='field')]
        results = report.combine(block,[base],[base],block)
        self.assertEqual([r['tag'] for r in results],['base','field','line_field'])
        self.assertEqual(block[1]['tag'],'field')
        with self.assertRaises(ValueError):
            report.combine(block,[base],[base],[dict(base,support='36')])
