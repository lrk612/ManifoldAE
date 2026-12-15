"""Lorenz paired denominators, witness identity and root-hash replay."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

TESTS = Path(__file__).resolve().parent
ATLAS = TESTS.parent/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),str(TESTS),*sys.path]):
    import weave_flow_report as report
    from test_slope_flow_report import sample


def fixture():
    base,event = sample()
    base.update(test_seed='451199',observations='f'*64,radius='1.2',gate_checked='339850',
                root_checked=str(39*7),gate_delta='0',root_delta='0',changed='0',rescued='0',
                damaged='0',root_hash='d'*64,beta='1.0',alpha='0.0',multiplier='1.0')
    fine = dict(base,n='319850',edges='319840',points='319854',covered='319850',overlap='4',
                switches='6',parent_switches='4',valid='5',hidden='0',compound='0',missed='0',
               soft='',hard='',root_hash='a'*64)
    summary,cases = [],[]
    for p in report.POLICIES:
        for g,source in [('1',base),('16',fine)]:
            r = dict(source,policy=p,grid=g)
            if p in ('wide','full'):
                r.update(multiplier='0.5',root_hash=('e' if g=='1' else 'b')*64)
            summary.append(r)
            for f in report.FIELDS:
                v = dict(event,criterion=f)
                v.update({k:r[k] for k in report.META})
                cases.append(v)
    return summary,cases,dict(base)


def replay(a,b):
    v = {k:a[k] for k in report.MODEL+('test_seed','trajectory','states','grid','policy','root_hash')}
    v.update(scaled=b['policy'],multiplier=b['multiplier'],scaled_hash=b['root_hash'],
             before='3',after='3',paired='3',missing='0',extra='0',id_errors='0',
             direction_errors='0',third_errors='0',same_hash='0',frame_changed='1',
             id='1',other_id='1',frame='1.0',other_frame=str(1.+2.**-42),path='0',lo16='16',
             hi16='17',src='1',dst='2',third='-1',frame_max=str(2.**-42),
             time_max=str(.01*2.**-42),reproduced='1',scaled_reproduced='1')
    return v


class TestWeaveFlowReport(unittest.TestCase):
    def test_archive_and_complete_pairs(self):
        refs,_ = report.archive()
        self.assertEqual(len(refs),18)
        summary,cases,ref = fixture()
        self.assertEqual(report.audit(summary,cases,ref),summary[0])
        for a,b in [(summary[:-1],cases),(summary,cases[:-1]),(summary,cases+cases[:1])]:
            with self.assertRaises(ValueError):
                report.audit(a,b,ref)

    def test_audit(self):
        data = fixture()
        for i,field,value in [(0,'test_seed','451198'),(0,'gate_checked','319850'),
                              (0,'root_checked','234'),(0,'rescued','1'),(0,'changed','1'),
                              (0,'states','7'),(0,'root_hash','nonhex'),(0,'unavailable','1'),
                              (10,'points','20000'),(10,'hard','0.1'),(10,'root_delta','nan'),
                              (10,'multiplier','1.0'),(11,'switches','4')]:
            summary,cases,ref = deepcopy(data)
            summary[i][field] = value
            with self.subTest(field=field),self.assertRaises(ValueError):
                report.audit(summary,cases,ref)

    def test_worst_examples(self):
        for field,value in [('id','3'),('parent_dst','1'),('lo16','32'),('frame','2'),
                            ('eq_error','1e-4'),('tie_gap','0.2'),('third','1'),('path','6')]:
            summary,cases,ref = fixture()
            cases[0][field] = value
            with self.subTest(field=field),self.assertRaises(ValueError):
                report.audit(summary,cases,ref)

    def test_hash_replay(self):
        data,_,_ = fixture()
        a,b = data[6],data[10]
        r = replay(a,b)
        report.replayed(r,a,b)
        for field,value in [('frame_changed','0'),('scaled_hash','d'*64),('reproduced','0'),
                            ('other_id','0'),('extra','1'),('paired','2'),('third_errors','1'),
                            ('direction_errors','1'),('frame_max','1e-5'),('other_frame','1.0')]:
            with self.subTest(field=field),self.assertRaises(ValueError):
                report.replayed(dict(r,**{field:value}),a,b)

    def test_full_collection(self):
        refs,old = report.archive()
        data = {}
        for stem,r in refs.items():
            summary,cases,_ = fixture()
            d = int(r['data_seed'])
            fixed = {k:r[k] for k in report.MODEL+('parents','radius','k')}
            for v in summary+cases:
                v.update(**fixed,trajectory=f'{d:064x}',states=f'{d+10:064x}')
                if v['policy']=='gain':
                    v['beta'] = r['beta']
                if 'parent_dst' in v:
                    v['parent_dst'] = r['parents'].split()[int(v['dst'])]
            batch = []
            for (p,q),g in report.product(report.PAIRS,report.GRIDS):
                a,b = [next(v for v in summary if v['grid']==g and v['policy']==k) for k in (p,q)]
                count = a['switches']
                batch.append(dict(replay(a,b),before=count,after=count,paired=count))
            data[stem] = {'summary.csv':summary,'cases.csv':cases,'roots.csv':batch}
        def read(path):
            return data[path.parent.name][path.name]
        with patch.object(report,'archive',return_value=(refs,old)),patch.object(report,'rows',read), \
                patch.object(Path,'glob',return_value=[Path(s)/'file' for s in refs]):
            records = report.collect(Path('raw'))
            self.assertEqual(len(records['flow']),18*7*2)
            self.assertEqual(len(records['flow_cases']),18*7*2*4)
            self.assertEqual(len(report.collect_roots(Path('raw'))['switches']),18*2*2)
