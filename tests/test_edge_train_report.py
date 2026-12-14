"""Training support, independent flow controls and paired winding counts."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from edge_train_report import FIT,FLOW,INNER,fits,flows,windows


def record(**fields):
    return {k:str(v) for k,v in fields.items()}


def flow(tags):
    return [record(tag=t,expert=k,frames=21,edges=19,pairs=152,kernels=10,
                   before=3,after=4,lost=2,rms=.04,updated=.041,drift=.002,
                   speed=1,moved_speed=1,variation=.2,moved_variation=.1,
                   ambient=.1,moved_ambient=.1) for k in range(2) for t in tags]


def audit(tags):
    return [record(expert=0,tag=t,span=s,roots=4,n=3,available=3,support=3,separated=3,
                   valid=3,invalid=0,base_invalid=0,new_invalid=0,before_invalid=0,
                   before=2,after=2,stable=2,kept=2,lost=0,added=0)
            for s in (1,3) for t in ('base',*tags)]


class EdgeTrainReportTests(unittest.TestCase):
    def test_zero_root_chart_only_omitted_from_separation_fit(self):
        joined,ref = flows(flow(FLOW),flow(INNER),['0','1'],42,40)
        self.assertEqual(len(joined),14)
        data = [record(tag=t,expert=0,n=21,edges=19,kernels=8,roots=4,depth=.01,
                       margin=.001,moved=3,hit=2,separated=2,clear=1,before=3,
                       after=3,lost=1,drift=.02,deficit=.01) for t in FIT]
        roots = {'0':4,'1':0}
        self.assertEqual(fits(data,roots,ref),data)
        for change in (dict(edges='18'),dict(n='22'),dict(clear='3'),dict(roots='5')):
            with self.subTest(change=change),self.assertRaises(ValueError):
                fits([dict(data[0],**change),*data[1:]],roots,ref)
        with self.assertRaises(ValueError):
            fits(data+[dict(data[0],expert='1')],roots,ref)

    def test_flow_controls_share_training_edges(self):
        for change in (dict(edges='18',pairs='144'),dict(lost='0'),dict(variation='.5')):
            inner = flow(INNER)
            inner[0].update(change)
            with self.subTest(change=change),self.assertRaises(ValueError):
                flows(flow(FLOW),inner,['0','1'],42,40)
        with self.assertRaises(ValueError):
            flows(flow(FLOW),flow(INNER)[:-1],['0','1'],42,40)
        with self.assertRaises(ValueError):
            flows([dict(r,pairs='151') for r in flow(FLOW)],
                  [dict(r,pairs='151') for r in flow(INNER)],['0','1'],42,40)

    def test_invalid_windows_are_not_losses(self):
        third = audit(INNER)
        r = third[1]
        r.update(record(valid=2,invalid=1,new_invalid=1,before_invalid=1,
                        before=1,after=1,stable=1,kept=1))
        data = windows(audit(FIT),audit(FLOW),third,{'0':4})
        self.assertEqual(len(data),22)
        self.assertEqual(sum(x['tag']=='base' for x in data),2)
        self.assertIn(r,data)
        r.update(before='2',lost='1',before_invalid='0')
        # Still a feasible summary if a different, formerly zero window became invalid.
        windows(audit(FIT),audit(FLOW),third,{'0':4})
        r['before_invalid'] = '1'
        with self.assertRaises(ValueError):
            windows(audit(FIT),audit(FLOW),third,{'0':4})

    def test_unpaired_windows_or_changed_support(self):
        for i,change in ((0,dict(stable='1')),(1,dict(support='2',separated='2',valid='2'))):
            third = audit(INNER)
            third[i].update(change)
            with self.subTest(i=i),self.assertRaises(ValueError):
                windows(audit(FIT),audit(FLOW),third,{'0':4})


if __name__=='__main__':
    unittest.main()
