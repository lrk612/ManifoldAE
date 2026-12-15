"""Hand-checked reconstructions of hidden, interrupted and sibling handoffs."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import span_flow_report as report


PARENTS = [0,1,0]


def example():
    events = []
    def add(path,lo,hi,a,b,levels,third=-1):
        # A higher third expert disqualifies the largest nominal gap.
        value = .03 if third==-1 else .9
        row = dict(id=len(events),path=path,lo16=lo,hi16=hi,frame=(lo+hi)/32,
                   src=a,dst=b,parent_src=PARENTS[a],parent_dst=PARENTS[b],levels=levels,
                   third=third,eq_error=0.,speed=2.,left=value,right=value,
                   tie_side=value,tie_gap=value,velocity_gap=.5,velocity_error=.25)
        events.append({k:str(v) for k,v in row.items()})

    # Path 0 has a third chart, path 1 returns to its original winner.
    add(0,0,16,0,2,'1',1)
    for p in range(2,10):
        add(p,1,2,0,2,'1 4 8 16')
    for p in (0,1):
        add(p,1,2,0,1,'4 8 16')
        add(p,6,7,1,2 if p==0 else 0,'4 8 16')
    return events


def summary():
    row = dict(stem='example',arm='prior',grid=1,n=20000,edges=19990,k=3,
               switches=9,child_switches=9,parent_switches=0,valid=8,interrupted=1,
               tie_fail=0,hidden=2,compound=1,missed=3,points=20000,bad=0,
               covered=20000,double_ok=0,overlap=0,inside=0,unavailable=0,
               parent_fail=0,child_fail=0,all_fail=0,fail=0)
    for field,value in zip(report.METRICS,(.03,.03,.5,.25)):
        row.update({field+'_id':1,field+'_max':value,field+'_p95':value})
    return {k:str(v) for k,v in row.items()}


class TestSpanFlowReport(unittest.TestCase):
    def test_reconstruct_and_drop_occluded_ties(self):
        owners,layers = report.ledger(example(),PARENTS)
        self.assertEqual(owners[1,[0,2,7]].tolist(),[0,1,0])
        self.assertEqual([len(v[0]) for v in layers.values()],[9,12,12,12])
        self.assertEqual(layers[1][1:],(2,1))
        cases = report.validate(summary(),layers[1],12)
        self.assertEqual({v['criterion'] for v in cases},{'tie_side','tie_gap','velocity_gap'})
        self.assertEqual({v['id'] for v in cases},{'1'})

    def test_reject_inconsistent_roots(self):
        for field,value in [('third','2'),('parent_dst','1'),('frame','2.'),
                            ('eq_error','0.1'),('levels','1 4'),('tie_side','0.4')]:
            with self.subTest(field=field),self.assertRaises(ValueError):
                data = example()
                data[0][field] = value
                report.ledger(data,PARENTS)

    def test_reject_wrong_counts_or_worst_event(self):
        _,layers = report.ledger(example(),PARENTS)
        for field,value in [('covered','19999'),('hidden','0'),('parent_switches','9'),
                            ('tie_gap_id','0'),('velocity_error_p95','0.5')]:
            with self.subTest(field=field),self.assertRaises(ValueError):
                report.validate(dict(summary(),**{field:value}),layers[1],12)
