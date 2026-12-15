"""Check the no-retuning controls, chart partitions and nested trial grid."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import slope_report as report
    import slope_run as run


class TestSlopeReport(unittest.TestCase):
    def test_pairs(self):
        plan = {tag:list(run.jobs(tag)) for tag in run.TAGS}
        self.assertEqual(sum(map(len,plan.values())),351)
        for tag,g in plan.items():
            self.assertEqual(len(g),len(set(map(run.stem,g))))
            if tag in ('slopeJFlow','slopeJFixed','slopeJShape','slopeJDraw','slopeJPair'):
                keys = {t[2:7] for t in plan[tag.replace('slopeJ','slope')]}
                self.assertEqual({t[2:7] for t in g},keys)
                if tag in ('slopeJShape','slopeJDraw'):
                    self.assertEqual({(t[2:7],t[7]) for t in g},
                                     {(k,arm) for k in keys for arm in run.comparison(k[1])})
        self.assertEqual(sum(map(len,report.control().values())),136)

    def test_fixed_input(self):
        ref = report.rows(ATLAS/'results/span_inverse_summary.csv')
        batch = [r for r in ref if r['update']=='anchor' and r['n']=='384' and
                 r['stem']=='klein_1_11_diffusion_7']
        anchor = {(r['stem'],r['domain'],r['expert']):r.copy() for r in batch if r['arm']=='prior'}
        report.validate_mesh(batch,anchor)
        next(r for r in batch if r['arm']=='prior')['folds']='1'
        with self.assertRaises(ValueError):
            report.validate_mesh(batch,anchor)

    def test_loss(self):
        t = dict(stem='a_b_c_d_e',name='a',data_seed='b',seed='c',phase='d',trial='e',
                 observations='abc',points='100',expert='2',steps='120',rms0='0.2',worst0='0.4')
        record = dict(t,update='local',weight='aa'*32,edges='40',calls='120',rms1='0.1',
                      worst1='0.2',loss0='0.08',loss1='0.02',slope0='0.2',slope1='0.1')
        def jobs(tag):
            return [('x',tag,*'abcde','local')] if tag=='slopeFit' else []
        with patch.object(report,'control',return_value={t['stem']:{'2':t}}),patch.object(
                report,'rows',return_value=[record]),patch.object(report,'jobs',jobs):
            self.assertEqual(len(report.training(ATLAS)[0]),1)
            for name,value in [('points','101'),('rms0','0.1'),('loss1','0.001'),('calls','0')]:
                with patch.dict(record,{name:value}),self.assertRaises(ValueError):
                    report.training(ATLAS)
