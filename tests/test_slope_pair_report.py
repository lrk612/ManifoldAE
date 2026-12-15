"""Counterexample provenance, event denominators and independent solver checks."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import slope_pair_report as audit


class TestSlopePairReport(unittest.TestCase):
    def test_derivative_cohort_is_optional_but_complete(self):
        archive,_,_ = audit.flow_references()
        models = {stem:cfg for stem,cfg in archive.items() if cfg[0]['phase']=='diffusion'}
        sites = audit.cohorts()
        root = Path('test')
        paths = [root/'slopeJPair'/(stem+'_all') for stem in models]
        with patch.object(Path,'exists',return_value=False):
            self.assertEqual(audit.jet_models(root,models),{})
        with patch.object(Path,'exists',return_value=True),patch.object(Path,'is_dir',return_value=True), \
                patch.object(Path,'glob') as scan:
            scan.return_value = paths
            arms = audit.jet_models(root,models)
            self.assertEqual(len(arms),9)
            count = replays = 0
            for stem,(ref,*_) in models.items():
                expected = ('firm','jet','identity','teacher') if ref['data_seed']=='1' else ('firm',)
                self.assertEqual(arms[stem],expected)
                n = len(audit.ARMS)+len(arms[stem])
                count += n
                replays += n*len(sites[ref['data_seed'],ref['seed']])
            self.assertEqual((count,replays),(81,557))
            for subset in (paths[:3],paths[:-1],paths+[root/'slopeJPair'/'unexpected_all']):
                scan.return_value = subset
                with self.assertRaises(ValueError):
                    audit.jet_models(root,models)

    def test_derivative_weights_match_the_training_support(self):
        ref = dict(stem='abc',name='lorenz',phase='diffusion',data_seed='1',seed='11',
                   trial='2',observations='obs')
        experts = [dict(ref,expert='3',points='100'),dict(ref,expert='6',points='201')]
        trained = [dict(r,update='jet',weight='a'*64) for r in experts]
        def load(path):
            return trained if path.name=='training.csv' else experts
        with patch.object(Path,'is_file',return_value=True),patch.object(audit,'rows',load):
            self.assertEqual(audit.jet_weight(Path('.'),ref,'jet'),'a'*64)
            for field,value in [('observations','other'),('weight','b'*64),('update','teacher'),('points','1')]:
                with patch.dict(trained[0],{field:value}),self.assertRaises(ValueError):
                    audit.jet_weight(Path('.'),ref,'jet')

    def test_derivative_tables_are_distinct(self):
        pilot,extra = audit.comparison('1'),audit.comparison('452001')
        records = [dict(dict.fromkeys(audit.META,arm),roots='2') for arm in pilot]
        with patch.object(audit,'rows',return_value=records):
            data,_ = audit.read_group(Path('.'),pilot)
            self.assertEqual(len(data),4)
            with self.assertRaises(ValueError):
                audit.read_group(Path('.'),audit.ARMS)
            with self.assertRaises(ValueError):
                audit.read_group(Path('.'),extra)
            del records[1:]
            self.assertEqual(set(audit.read_group(Path('.'),extra)[0]),{('firm',)})
            with self.assertRaises(ValueError):
                audit.read_group(Path('.'),pilot)

    def test_fixed_cohorts_and_metadata(self):
        archive = audit.cohorts()
        self.assertEqual(len(archive),9)
        self.assertEqual(sum(len(g) for g in archive.values()),61)
        group = archive['1','11']
        batch = []
        report = {}
        for source in ('quarter','severe'):
            count = sum(r['source']==source for r in group.values())
            report[source] = count
            for metric in ('accurate','isolated','shared','collision'):
                report[source+'_'+metric] = count if metric in ('accurate','isolated') else 0
        for case in group.values():
            batch.append(dict(case,src='0',dst='2',src_parent='0',dst_parent='1',left='.02',right='.01',
                              shared_gap='',accurate='1',distinct='1',isolated='1',shared='0',collision='0',
                              point=case.get('point','c'*64),replay_point='c'*64))
        cache = {}
        audit.replay(report,batch,group,[0,1,1],cache)
        with self.assertRaises(ValueError):
            audit.replay(report,batch[:-1],group,[0,1,1],cache)
        with self.assertRaises(ValueError):
            audit.replay(report,batch,group,[0,1,0],cache)
        batch[0]['replay_point'] = 'b'*64
        with self.assertRaises(ValueError):
            audit.replay(report,batch,group,[0,1,1],cache)

    def test_fresh_counts(self):
        n = 19990
        row = dict(stem='s',update='local',n=20000,edges=n,k=2,lineage='0 1',covered=19998,bad=3,
                   overlap=20,double_ok=19,points=20020,unavailable=2,switches=40,inside=19,fail=2,
                   parent_switches=40,child_switches=0,parent_fail=2,child_fail=0,all_fail=4,
                   safe=18,both_ok=38,segments=20000,skipped_segments=2*n-20000,pairs=10**8,
                   skipped_pairs=2*(n*(n-1)//2-10*1998)-10**8,chords=20,unrefined_pairs=10**8-20,
                   roots=7,rejected=13,ode_checked=2,ode_unchecked=5,hermite=5,top=3,over05=2,
                   over10=1,top_over05=1,top_over10=0,distance=.15,top_distance=.07,tracks='a')
        ref = dict(row,trajectory='a')
        audit.summary(row,[0,1],ref)
        for bad in (dict(edges=20000),dict(covered=19997),dict(unrefined_pairs=10**8),
                    dict(top_over10=1),dict(ode_unchecked=7),dict(inside=20),dict(tracks='b')):
            with self.assertRaises(ValueError):
                audit.summary(dict(row,**bad),[0,1],ref)

    def test_confirmations_and_worst_cases(self):
        row = dict(ode_checked=2,ode_confirmed=2,ode_top=1,roots=5,hermite=5,top=1,
                   distance=.14,top_distance=.07)
        cases = []
        for i,d in enumerate((.14,.07)):
            r = dict(expert=0,parent=0,first=i,second=2000,u=.3,v=.6,code_gap=0.,distance=d,
                     both_top=str(i),confirmed=1,confirmed_top=i)
            for prefix in ('dense_','restart_'):
                result = dict(u=.3,v=.6,distance=d,code_gap=0.,angle=.8,decoded=0.,margin_a=.2,
                              margin_b=.5,error_a=.08,error_b=.07,owner_a=1-i,owner_b=0,
                              valid='1',both_top=str(i))
                r.update({prefix+k:v for k,v in result.items()})
            cases.append(r)
        audit.contacts(row,cases,[0,1])
        self.assertEqual([e['worst_top'] for e in cases],[0,1])
        self.assertEqual(row['ode_confirmed_max'],.14)
        for bad in (dict(first=1999),dict(parent=1),dict(restart_u=.1),dict(restart_code_gap=.02)):
            with self.assertRaises(ValueError):
                audit.contacts(row,[dict(cases[0],**bad),cases[1]],[0,1])

    def test_seam_edges(self):
        row = dict(fail=1,switches=2,both_max=.09)
        a = dict(path=4,index=3,src=0,dst=1,src_parent=0,dst_parent=1,both=.09,inside='1',safe=0)
        b = dict(a,index=123,both=.03,safe=1)
        audit.seams(row,[b,a],[0,1])
        self.assertEqual(a['rank'],1)
        with self.assertRaises(ValueError):
            audit.seams(row,[a,dict(b,index=1999)],[0,1])
