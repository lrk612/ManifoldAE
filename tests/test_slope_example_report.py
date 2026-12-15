"""Cross-check witness identity, the full oracle and independent branch assignments."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from slope_example import distinct
    import slope_example_report as audit


class TestSlopeExampleReport(unittest.TestCase):
    def test_distinct(self):
        err = torch.tensor([[.03,.04,.06],[.03,.05,.09]],dtype=torch.double)
        permit = torch.tensor([[True,False,True],[True,False,False]])
        self.assertEqual(distinct(err,permit),(.06,2,0))
        self.assertEqual(distinct(err,torch.ones_like(permit)),(.04,1,0))
        permit[0,2] = False
        self.assertEqual(distinct(err,permit),(None,-1,-1))
        self.assertEqual(distinct(err*0,torch.ones_like(permit)),(0.,0,1))
        with self.assertRaises(ValueError):
            distinct(err,permit[:,1:])
        err[1,2] = torch.nan
        with self.assertRaises(ValueError):
            distinct(err,permit)

    def setUp(self):
        self.pairs = dict(pair=[],pair_contacts=[])
        self.files = {}
        for stem in map(str,range(9)):
            folder = Path('slopeExample')/stem
            summary,lines,errors = [],[],[]
            self.files.update({folder/'summary.csv':summary,folder/'errors.csv':errors,
                               folder/'lines.csv':lines})
            for i,arm in enumerate(audit.ARMS):
                model = dict(stem=stem,k='3',update=arm,weight=str(i)*64)
                self.pairs['pair'].append(model)
                for j in range(2):
                    meta = dict(stem=stem,expert='0',first=str(j),second='101',data_seed='1',
                                seed='11',trial='2',test_seed='451195',update=arm,
                                point=f'{2*int(stem)+j:064x}',weight=model['weight'])
                    summary.append(dict(meta,k='3',distance='.06',gap='0',left='0',right='0',
                            shared='1',error_a='.03',error_b='.03',best='.04',i='1',j='0',
                            restricted='' if j else '.06',m='-1' if j else '2',n='-1' if j else '0'))
                    for t,(a,b,ga,gb) in enumerate([('.03','.03','0','0'),('.04','.05','.5','.6'),
                                                     ('.06','.09','.6' if j else '.4','.5')]):
                        errors.append(dict(meta,chart=str(t),err_a=a,err_b=b,gap_a=ga,gap_b=gb))
                    if arm!='firm':
                        continue
                    self.pairs['pair_contacts'].append(dict(meta,confirmed_top='1',restart_distance='.06',
                            restart_error_a='.03',restart_error_b='.03',restart_code_gap='0'))
                    for branch in '01':
                        for index in range(51):
                            lines.append(dict(meta,branch=branch,index=str(index),offset=str((index-25)/100),
                                    owner='0',in_band='1',x1='-.03' if branch=='0' else '.03',x2='0',
                                    y1='0',y2='0',z1='.6',z2='1.'))

    def collect(self):
        with patch.object(audit,'rows',self.files.__getitem__),patch.object(audit,'table') as write:
            out = audit.collect(Path('.'),Path('.'),self.pairs)
            self.assertEqual([v.args[0].name for v in write.call_args_list],
                             ['slope_examples.csv','slope_lines.csv','slope_alternatives.csv'])
            return out

    def test_witness_cohort(self):
        out = self.collect()
        self.assertEqual(list(map(len,out.values())),[54,1836,162])
        for field,v in [('confirmed_top','0'),('restart_distance','.2'),('restart_error_b','.06')]:
            with patch.dict(self.pairs['pair_contacts'][0],{field:v}),self.assertRaises(ValueError):
                self.collect()
        with patch.dict(self.pairs['pair_contacts'][0],restart_distance='.060000002'):
            self.collect()

    def test_point_identity_optima_and_owners(self):
        folder = Path('slopeExample/0')
        records = self.files[folder/'summary.csv']
        with patch.dict(records[2],gap='.01'),self.assertRaises(ValueError):
            self.collect()
        for change in (dict(point='e'*64),dict(weight='b'*64),dict(i='0'),dict(n='1'),
                       dict(left='1'),dict(best='.03'),dict(shared='0'),dict(distance='.01')):
            with patch.dict(records[0],change),self.assertRaises(ValueError):
                self.collect()
        errors = self.files[folder/'errors.csv']
        for change in (dict(chart='0'),dict(err_a='.01'),dict(gap_a='.4'),dict(err_b='nan')):
            with patch.dict(errors[1],change),self.assertRaises(ValueError):
                self.collect()

    def test_curve_center_and_grid(self):
        line = self.files[Path('slopeExample/0/lines.csv')][25]
        for change in (dict(x1='.03'),dict(z1='.7'),dict(y1='.02'),dict(index='1'),
                       dict(offset='.02'),dict(owner='1'),dict(point='a'*64)):
            with patch.dict(line,change),self.assertRaises(ValueError):
                self.collect()
