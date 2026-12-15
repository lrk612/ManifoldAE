"""Pairing guards must catch an extra run, a different reverse path or RNG drift."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import origin_report as report


class OriginReport(unittest.TestCase):
    def test_all_noise_draws_required(self):
        rows = [{'source':s} for s in ('originP2','originD2')]
        report.exactly(rows,'source',['originD2','originP2'],'teacher')
        with self.assertRaises(ValueError):
            report.exactly(rows[:1]*2,'source',['originD2','originP2'],'teacher')
        with self.assertRaises(ValueError):
            report.shared(rows,['source'],'mismatch')

    def test_switch_and_initial_draw_are_held_fixed_within_each_arm(self):
        data = [dict(stage=label,mode=route,draw='1',initial='seedlist',switch='0.7',
                     soft_delta='0',w1='.01',parameters='300000')
                for label in ('original','distilled') for route in ('soft','hard')]
        ref = [dict(**row,seed='11',model='calibrated') for row in data]
        with patch.object(report,'take',return_value=data),patch.object(report,'SEEDS',(11,)):
            self.assertEqual(report.switched(ATLAS,'torus',ref),data)
            for field in ('initial','switch','draw','stage','mode','parameters','soft_delta'):
                with self.subTest(field=field),patch.dict(data[-1],{field:'1.3'}):
                    with self.assertRaises(ValueError):
                        report.switched(ATLAS,'torus',ref)


if __name__=='__main__':
    unittest.main()
