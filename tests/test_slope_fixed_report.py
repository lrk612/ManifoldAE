"""Fixed-root ledgers must stay paired across all updates and side counts."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import slope_fixed as fixed
    import slope_fixed_report as report


class TestSlopeFixedReport(unittest.TestCase):
    def setUp(self):
        # All three switches touch at least one active chart. Keep the empty stratum.
        events = [dict(id=i,path=0,lo16=i,hi16=i+1,frame=(i+.5)/16,src=src,dst=dst,
                       speed=1.,third=-1) for i,(src,dst) in enumerate(((0,1),(1,2),(2,1)))]
        active = torch.tensor([False,True,True])
        def response(x):
            t = torch.tensor(x,dtype=torch.double)
            return dict(left=t,right=.5*t,tie_side=t,tie_gap=t,velocity_gap=2*t,velocity_error=t)
        values = {arm:response([.02,.09,.04] if arm=='base' else [.03,.04,.08])
                  for arm in fixed.ARMS}
        summary,cases = fixed.summarize(events,active,values)
        meta = dict(name='lorenz',seed=11,data_seed=1,phase='diffusion',test_seed=451190,
                    trial=2,arm='prior',grid=16,stem='trial',observations='b'*64,k=3,active=2,roots='a'*64)
        def csv(batch):
            return [{k:str(v) for k,v in {**meta,**r}.items()} for r in batch]
        self.summary,self.cases = csv(summary),csv(cases)
        controls = {r['update']:r.copy() for r in self.summary
                    if r['sides']=='all' and r['update'] in ('base','anchor')}
        worst = {(r['update'],r['criterion']):r.copy() for r in self.cases
                 if r['sides']=='all' and r['update'] in controls and r['criterion']!='velocity_error'}
        self.refs = controls,{'1','2'},worst

    def test_collect_and_empty_groups(self):
        with patch.object(report,'references',return_value=[('trial',self.refs)]),\
             patch.object(Path,'glob',return_value=[Path('trial/summary.csv')]),\
             patch.object(report,'rows',side_effect=[self.summary,self.cases]),\
             patch.object(report,'table') as output:
            data = report.collect(Path('raw'),Path('dest'))
        self.assertEqual((len(data['fixed']),len(data['fixed_cases'])),(28,84))
        self.assertEqual([call.args[0].name for call in output.call_args_list],
                         ['slope_fixed.csv','slope_fixed_cases.csv'])

    def test_unpaired_cases_and_counters(self):
        for key,value in [('valid','2'),('rescued','1'),('velocity_gap_max','.3'),
                          ('roots','d'*64),('velocity_error_id','0')]:
            batch = deepcopy(self.summary)
            batch[0][key] = value
            with self.subTest(key=key),self.assertRaises(ValueError):
                report.audit(batch,self.cases,*self.refs)
        for key,value in [('src_active','0'),('frame','17'),('base','1'),('id','100')]:
            batch = deepcopy(self.cases)
            batch[-1][key] = value
            with self.subTest(key=key),self.assertRaises(ValueError):
                report.audit(self.summary,batch,*self.refs)
        with self.assertRaisesRegex(ValueError,'missing/duplicate'):
            report.audit(self.summary,self.cases[:-1],*self.refs)
