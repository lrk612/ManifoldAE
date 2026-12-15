"""Surface report checks with small CSV fixtures and no training dependencies."""
from collections import defaultdict
from contextlib import ExitStack
import csv
from itertools import product
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import island_surface_report as report


def write(path,data):
    fields = list(dict.fromkeys(k for row in data for k in row))
    with path.open('w',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(data)


def fixture(mode):
    data = defaultdict(list)
    split = int(mode=='diffusion')
    key = dict(name='klein',seed=11,mode=mode,data_seed=1)
    metrics = dict(hard=.02,hard_max=.04,hard_ok=1,soft=.01,soft_max=.03,soft_ok=1)
    for i in range(4):
        data['screen'].append(dict(expert=i,points=1300,conflicts=int(i==0)*split,extra=0))
    for arm in (report.ARMS if split else report.ARMS[:1]):
        branch = arm in ('quarter','axis')
        k = 4+int(branch)
        meta = dict(**key,arm=arm)
        data['training'].append(dict(**meta,selected=split,added=0,k=k,initial_steps=6000,
            gate_steps=3000*split,head_steps=2000*int(branch),observations='training',batch=128,
            steps=3000,candidates=5200,graph='edges',edges=20,gate='gate'))
        for n in (96,192):
            g = dict(**meta,grid=n,allocated=k,mesh_points=n*n,scan_points=65536,U_overlap_points=0,
                     U_covered_points=n*n,U_double_ok_points=0,**metrics)
            for d in 'AU':
                chart = dict(components=1,vertices=n*n,simplices=25,outside_largest=0,
                             overlap_pairs=split,over10=0,distance=.04*split)
                data['charts'].append(dict(**meta,grid=n,domain=d,expert=0,**chart))
                stats = dict(chart,active=1,inactive=k-1,disconnected=0,pair_opportunities=200)
                g.update({d+'_'+f:v for f,v in stats.items()})
                if n==192:
                    r = dict(**meta,grid=n,domain=d,limit=12,radius=1,attempts=split,
                             tried_pairs=split,solved_pairs=split,overlap_pairs=split,
                             confirmed=split,over10=0,worst_arm=split*int(d=='A'),status='no_overlap')
                    if split:
                        r.update(expert=0,status='confirmed',valid=1,pl_max=.04,rank=1,
                                 margin0=.2,margin1=.1,z_distance=1.e-12,distance=.042)
                    data['roots'].append(r)
            data['geometry'].append(g)
    for arm in report.ARMS:
        reuse = 'axis' if arm=='quarter' and split else ''
        if not split and arm!='difference':
            reuse = 'difference'
        meta = dict(**key,arm=arm,reuse=reuse,triggered=split)
        for kind,n in report.GRIDS.items():
            for policy in ('raw','timed'):
                data['reconstruction'].append(dict(**meta,sample_set=kind,grid=n,n=n*n,
                    policy=policy,observations=kind,**metrics))
        if mode=='diffusion':
            for draw,policy in product(report.DRAWS,('soft','hard')):
                data['samples'].append(dict(meta,draw=draw,mode=policy,policy='timed',initial=str(draw),
                    parameters=777,n=5000,steps=100,switch=.65,recalibrated=1,
                    soft_delta=0.,hard_delta=0.,w1=.021))
    return data


def descendants(mode,trigger):
    base = fixture(mode)
    source = base['training'][-1]
    k,arm = source['k'],source['arm']
    out = defaultdict(list)
    for i in range(k):
        hit = trigger and not i
        out['screen'].append(dict(expert=i,candidates=5200//k,owners=5000//k,
                                  components=1+hit,second=16*hit,selected=int(hit),
                                  positive=25 if hit else ''))
    if not trigger:
        return out
    for new in report.TRANSFER:
        split = int(new!='continue')
        out['training'].append(dict(source,arm=new,source='islandSurface',source_arm=arm,
            selected=1,added=1,k=k+split,branches=split,head_steps=2000*split,parameters=500+100*split))
        for field in ('geometry','charts','roots','reconstruction','samples'):
            for old in base[field]:
                if old['arm']!=arm or old.get('sample_set')=='mesh':
                    continue
                r = dict(old,arm=new)
                for f in ('reuse','triggered','sample_set'):
                    r.pop(f,None)
                if field=='geometry':
                    r.update(allocated=k+split,A_inactive=k+split-1,U_inactive=k+split-1)
                if field=='reconstruction':
                    r.pop('grid')
                if field=='samples':
                    r['parameters'] += 100*split
                out[field].append(r)
    return out


class TestSurfaceReport(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        stack.enter_context(patch.object(report,'SURFACES',('klein',)))
        stack.enter_context(patch.object(report,'SEEDS',(11,)))
        for mode in report.MODES:
            folder = self.root/'islandSurface'/'klein'/mode/'s11'
            folder.mkdir(parents=True)
            for field,data in fixture(mode).items():
                write(folder/(field+'.csv'),data)
            if mode=='diffusion':
                self.folder = folder

    def test_preserve_actual_row_counts_and_context(self):
        dest = self.root/'tables'
        report.collect(self.root,dest)
        sizes = dict(screen=8,training=5,charts=20,geometry=10,roots=10,reconstruction=32,samples=24)
        for field,size in sizes.items():
            rows = report.take(dest/f'island_surface_{field}.csv',name='klein',seed=11)
            self.assertEqual(len(rows),size)
            if field in ('training','charts','geometry','roots'):
                self.assertEqual({r['arm'] for r in rows if r['mode']=='clean'},{'difference'})

    def test_reject_unpaired_or_inconsistent_tables_before_writing(self):
        dest = self.root/'tables'
        data = fixture('diffusion')
        for field,i,change in [('training',3,dict(gate='other')),('screen',1,dict(extra=1)),
                                ('charts',1,dict(vertices=4)),('roots',1,dict(z_distance=.1)),
                                ('geometry',0,dict(soft=.019)),('geometry',1,dict(U_covered_points=1)),
                                ('samples',0,dict(initial='unpaired')),('samples',23,dict(w1=.1)),
                                ('reconstruction',15,dict(reuse='')),('reconstruction',7,dict(hard=.01))]:
            with self.subTest(table=field,change=change):
                path = self.folder/(field+'.csv')
                batch = data[field].copy()
                batch[i] = dict(batch[i],**change)
                write(path,batch)
                with self.assertRaises(ValueError):
                    report.collect(self.root,dest)
                self.assertFalse(dest.exists())
                write(path,data[field])

    def transfer(self,trigger_clean=False):
        for mode in report.MODES:
            folder = self.root/'islandTransfer'/'klein'/mode/'s11'
            folder.mkdir(parents=True)
            for field,data in descendants(mode,trigger_clean or mode=='diffusion').items():
                write(folder/(field+'.csv'),data)
        return self.root/'islandTransfer'/'klein'/'diffusion'/'s11'

    def test_transfer_keeps_only_actual_descendants(self):
        self.transfer()
        data = report.collect_transfer(self.root,self.root/'tables')
        self.assertEqual({k:len(v) for k,v in data.items()},
                         dict(screen=9,training=3,geometry=6,charts=12,roots=6,reconstruction=6,samples=18))
        self.assertEqual({r['source_arm'] for r in data['screen']},{'quarter','difference'})
        self.assertEqual({r['source_arm'] for r in data['training']},{'quarter'})
        self.assertEqual({r['grid'] for r in data['reconstruction']},{'256'})
        for field in data:
            self.assertTrue((self.root/'tables'/f'island_transfer_{field}.csv').exists())

    def test_transfer_can_split_an_unsplit_source(self):
        self.transfer(trigger_clean=True)
        data = report.collect_transfer(self.root,self.root/'tables')
        self.assertEqual({r['source_arm'] for r in data['training']},{'quarter','difference'})
        self.assertEqual(len(data['samples']),18)

    def test_reject_bad_selection_capacity_lineage_and_unpaired_evaluations(self):
        folder = self.transfer()
        dest = self.root/'tables'
        data = descendants('diffusion',True)
        for field,i,change in [('screen',0,dict(second=15)),('screen',1,dict(owners=999)),
                                ('training',1,dict(parameters=599)),('training',0,dict(source_arm='difference')),
                                ('samples',0,dict(initial='other')),('samples',6,dict(parameters=776)),
                                ('reconstruction',3,dict(observations='other')),('charts',0,dict(expert=1))]:
            with self.subTest(table=field,change=change):
                path = folder/(field+'.csv')
                batch = data[field].copy()
                batch[i] = dict(batch[i],**change)
                write(path,batch)
                with self.assertRaises(ValueError):
                    report.collect_transfer(self.root,dest)
                self.assertFalse(dest.exists())
                write(path,data[field])
        write(folder.parent.parent/'clean'/'s11'/'training.csv',data['training'])
        with self.assertRaises(ValueError):
            report.collect_transfer(self.root,dest)
