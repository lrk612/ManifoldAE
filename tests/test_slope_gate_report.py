"""Training objective, replay scores and contact denominators for the scalar gate."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import slope_gate_report as gate


def fixed():
    meta = {f:'1' for f in gate.FIT}
    meta.update(expert='0',first='4',second='40',point='a'*64,beta='2',
                risk_a='.0375',risk_b='.01',right='0',margin_b='0',accurate='1',error_b='.01')
    base = dict(meta,left='0',margin_a='0',original='1',different='0',shared='1',error_a='.04')
    # At A the penalty on expert 0 is 1. The other expert has zero risk
    # and trails by .5 before calibration. Increasing beta by 1 gives a .5 lead.
    gain = dict(meta,left='1',margin_a='.5',original='0',different='1',shared='0',error_a='.015')
    group = dict(metric=base,gain=gain,rank=dict(gain,margin_a='9'))
    example = dict(base,point='b'*64,test_seed='451195',gap='0',distance='.05')
    charts = {'0':dict(err_a='.04',err_b='.01',gap_a='0',gap_b='0'),
              '1':dict(err_a='.015',err_b='.08',gap_a='.5',gap_b='9')}
    return group,example,charts


class TestSlopeGateReport(unittest.TestCase):
    def test_calibration(self):
        row = dict(stem='one',beta=2,loss0=3,loss1=2,available=4500,train_bad=520)
        gate.calibration(row)
        gate.calibration(dict(row,beta=1,loss1=3))
        for f,v in [('beta',.9),('loss1',4),('loss1',2.75),('train_bad',499)]:
            with self.subTest(f=f),self.assertRaises(ValueError):
                gate.calibration(dict(row,**{f:v}))

    def test_original_and_new_winners(self):
        group,example,charts = fixed()
        gate.replay(group,example,charts)
        self.assertEqual(group['gain']['example_point'],example['point'])
        self.assertEqual(group['gain']['same_point'],0)
        self.assertEqual(group['gain']['error_delta_a'],0.)
        for change in [dict(left='0'),dict(error_a='.04'),dict(shared='1'),
                       dict(margin_a='.6'),dict(risk_a='.05')]:
            group,example,charts = fixed()
            group['gain'].update(change)
            with self.subTest(change=change),self.assertRaises(ValueError):
                gate.replay(group,example,charts)

    def test_clipped_mesh(self):
        group = [dict(domain=d,expert=str(i),pieces='1',margin=m,cuts='0',components='1',
                      boundaries='1',euler='1',split_links='0',uncertain='0',degenerate='0',
                      folds='0',contacts='0',disk='1',pl_pass='1')
                 for d,m in [('A','0'),('U','.5')] for i in range(8)]
        gate.mesh(group)
        group[-1]['folds'] = '1'
        with self.assertRaises(ValueError):
            gate.mesh(group)
        group[-1]['pl_pass'] = '0'
        gate.mesh(group)
        with self.assertRaises(ValueError):
            gate.mesh(group[:-1])

    def test_empty_scan_still_needs_full_denominators(self):
        r = dict(stem='example',segments=0,pairs=0,chords=0,roots=0,skipped_segments=19990,
                 skipped_pairs=19990*19989//2-19980,unrefined_pairs=0,rejected=0,hermite=0,
                 top=0,over05=0,over10=0,top_over05=0,top_over10=0,distance=0,top_distance=0,
                 checked=0,confirmed=0,confirmed_top=0)
        gate.contact_scan(r,[],[0])
        with self.assertRaises(ValueError):
            gate.contact_scan(dict(r,skipped_pairs=0),[],[0])
        with self.assertRaises(ValueError):
            gate.contact_scan(dict(r,confirmed_top=1),[],[0])
