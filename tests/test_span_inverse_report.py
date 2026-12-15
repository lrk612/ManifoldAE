"""Synthetic audit of all 15 Klein jobs, without checkpoints or writes."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import span_inverse_report as rep


class TestSpanInverseReport(unittest.TestCase):
    def setUp(self):
        self.data = {}
        self.models = []
        self.jobs = {'spanHead':[],'spanInverse':[]}
        for seed in range(7):
            stem = f'klein_1_{seed}_diffusion_7'
            meta = dict(name='klein',seed=str(seed),phase='diffusion',data_seed='1',
                        trial='7',observations='a'*64,stem=stem)
            header = dict(meta,k='8',changed='2' if seed<4 else '0',mode='diffusion')
            self.models.append(dict(header,cohort='witness' if seed==1 else 'paired'))
            for update in (('head','anchor','patch') if seed<4 else ('head',)):
                head = update=='head'
                tag = 'spanHead' if head else 'spanInverse'
                key = stem if head else stem+'_'+update
                self.jobs[tag].append(Path(tag)/key/'summary.csv')
                info = dict(header if head else meta,weight='f'*64,update=update)
                self.data[key] = dict(training=[],summary=[],fine=[],fold=[])
                job = self.data[key]
                for k in map(str,range(8)):
                    chart = dict(info,expert=k)
                    if head:
                        job['training'].append(dict(chart,rounds=int(k=='0' and seed<4),calls=5,
                            owners=625,probes=1000,before=.01,after=.05,raw_min=.05,
                            raw_drift=.008,replayed_drift=.008,drift=.008,proxy_norm=.012,
                            factor=1.,negative=0,raw_remaining='0',remaining='0',weak=1))
                    elif k=='0':
                        job['training'].append(dict(chart,points=1000,steps=120,rms0=.02,
                                                  rms1=.01,worst0=.06,worst1=.03))
                    job['fold'].append(dict(chart,grid=384,probes=1296,brackets=0,
                                           singular=0,collision=0,vertex_sigma_min=.05))
                    for domain in 'AU':
                        job['fine'].append(dict(chart,domain=domain,grid=512,vertices=32768,
                            edges=90000,flips=0,join_edges=0,join_flips=0,zeros=0,
                            sigma_min=.25,det=.5,u=.25/512,v=.5/512,gap=0.,cos_min=.9,jump_max=.1))
                        for n in ('192','384'):
                            for arm in ('prior','metric'):
                                job['summary'].append(dict(chart,n=n,arm=arm,domain=domain,
                                    margin=.5 if domain=='U' else 0.,vertices=int(n)**2,hard=.002,
                                    soft=.003,covered=int(n)**2,overlap=102,double_ok=100,
                                    pieces=100,cuts=12,components=1,euler=1,boundaries=1,split_links=0,
                                    uncertain=0,folds=0,contacts=0,degenerate=0,disk=1,pl_pass=1,reason='pass'))

    def collect(self):
        def read(path):
            if path.name=='echo_merge_branches.csv':
                return self.models
            return self.data[path.parent.name][path.stem]
        with patch.object(Path,'glob',lambda p,g:self.jobs[p.name]),\
             patch.object(rep,'rows',side_effect=read),patch.object(rep,'table') as write:
            try:
                batches = rep.collect(Path('raw'),Path('dest'))
            except ValueError:
                write.assert_not_called()
                raise
            self.assertEqual(write.call_count,8)
            return batches

    def test_complete_pairing(self):
        data = self.collect()
        self.assertEqual({k:len(v) for k,v in data.items()},dict(head_training=56,head_summary=448,
            head_geometry=28,inverse_training=8,inverse_summary=512,inverse_geometry=32,
            inverse_fold=64,inverse_fine=128))
        self.assertTrue(all(r['U_pl_pass']==8 for r in data['inverse_geometry']))

    def test_incomplete_and_mismatched_records(self):
        task = self.data['klein_1_0_diffusion_7_patch']
        for part,field,value in [('fine','vertices',12),('fold','probes',100),('training','expert','5'),
                                 ('summary','pieces',99),('summary','weight','e'*64),
                                 ('summary','phase','bad')]:
            row = task[part][0]
            old = row[field]
            row[field] = value
            with self.subTest(part=part,field=field), self.assertRaises(ValueError):
                self.collect()
            row[field] = old
        task['summary'][0] = task['summary'][1]
        with self.assertRaisesRegex(ValueError,'missing/duplicate'):
            self.collect()

    def test_reject_invalid_rms_replay(self):
        self.data['klein_1_0_diffusion_7']['training'][0]['replayed_drift'] = .012
        with self.assertRaises(ValueError):
            self.collect()
