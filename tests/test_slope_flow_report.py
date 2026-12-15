"""Two-grid roots, gate hashes and original four-grid IDs."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import slope_flow_report as report


def sample():
    summary = dict(name='lorenz',stem='lorenz_1_11_diffusion_2',seed=11,data_seed=1,
                   trial=2,phase='diffusion',update='base',test_seed=451190,arm='metric',
                   grid=1,trajectory='a'*64,states='b'*64,weight='c'*64,k=3,parents='0 1 0',
                   n=20000,edges=19990,points=20001,bad=0,covered=20000,overlap=1,
                   double_ok=1,unavailable=0,switches=3,parent_switches=1,child_switches=2,
                   parent_fail=0,child_fail=1,inside=0,fail=1,all_fail=1,valid=2,interrupted=1,
                   tie_fail=1,hidden=2,compound=1,missed=3,rounding_changes=0,soft=.001,hard=.002)
    event = dict(id=2,span_id=4,path=1,lo16=33,hi16=34,frame=2.1,src=0,dst=2,
                 parent_src=0,parent_dst=0,eq_error=1.e-10,third=-1,left=.04,right=.06,
                 tie_side=.06,tie_gap=.03,speed=2.,velocity_gap=.5,velocity_error=.4,
                 levels='1 16',criterion='tie_side')
    for f in report.FIELDS:
        summary.update({f+'_max':event[f],f+'_p95':event[f]*.95,f+'_id':2})
    event.update({k:summary[k] for k in report.META})
    return [{k:str(v) for k,v in row.items()} for row in (summary,event)]


class TestSlopeFlowReport(unittest.TestCase):
    def test_frame_and_switch_denominators(self):
        r,_ = sample()
        fine = dict(switches=6,rounding_changes='0')
        report.validate(r,fine)
        for field,v in [('edges','20000'),('covered','19999'),('child_switches','1'),
                        ('missed','0'),('hidden','1'),('tie_fail','0'),('hard','nan')]:
            with self.subTest(field=field),self.assertRaises(ValueError):
                report.validate(dict(r,**{field:v}),fine)

    def test_visible_worst_root(self):
        r,e = sample()
        report.root_case(e,r,[0,1,0])
        for field,v in [('third','1'),('parent_dst','1'),('lo16','41'),('weight','d'*64),
                        ('tie_side','.04'),('tie_gap','.16'),('eq_error','1e-6'),('id','1')]:
            with self.subTest(field=field),self.assertRaises(ValueError):
                report.root_case(dict(e,**{field:v}),r,[0,1,0])

    def test_old_ids_are_not_dense_run_ids(self):
        r,e = sample()
        key = r['stem'],'base','1'
        old = {key:dict(observations=r['trajectory'],states=r['states'],weight=r['weight'],
                        tie_side_id='4',tie_side_max=r['tie_side_max'],tie_side_p95=r['tie_side_p95'])}
        cases = {(*key,'tie_side'):dict(e,id='4')}
        report.match(r,[e],old,cases)
        with self.assertRaises(ValueError):
            report.match(r,[dict(e,span_id='2')],old,cases)
        with self.assertRaises(ValueError):
            report.match(dict(r,states='d'*64),[e],old,cases)

    def test_jet_weights_support_and_shared_paths(self):
        summary,event = sample()
        folder = Path('raw/slopeJFlow')/summary['stem']
        ref = dict(summary,observations='1'*64)
        cfg = ref,[0,1,0],{},{}
        support = dict(stem=folder.name,expert='1',points='310',steps='120')
        batches,roots = [],[]
        files = {report.RESULTS/'span_transfer_repairs.csv':[support],
                 folder/'summary.csv':batches,folder/'cases.csv':roots}
        tracks = {}
        for i,arm in enumerate(report.JETS):
            path = Path('raw/slopeJet')/(folder.name+'_'+arm)/'training.csv'
            weight = str(i+2)*64
            files[path] = [{**ref,**support,'update':arm,'weight':weight}]
            for split,letter in zip(report.SPLITS,('a','d')):
                tracks['1',split] = letter*64,'b'*64
                for grid in report.GRIDS:
                    meta = dict(update=arm,test_seed=split,weight=weight,trajectory=letter*64,grid=grid)
                    row = dict(summary,**meta)
                    if grid=='16':
                        row.update(n='319850',edges='319840',points='319851',covered='319850',
                                   switches='6',parent_switches='4',valid='5',hidden='0',
                                   compound='0',missed='0',soft='',hard='')
                    batches.append(row)
                    roots.extend(dict(event,criterion=f,**meta) for f in report.FIELDS)
        with patch.object(report,'rows',side_effect=files.__getitem__):
            def audit():
                return report.audit(folder,cfg,{},{},tracks)
            self.assertEqual([len(v) for v in audit()],[16,64])
            for obj,k,v in [(files[path][0],'weight','f'*64),(files[path][0],'points','290'),
                            (batches[-1],'states','a'*64),(batches[-1],'update','anchor')]:
                with self.subTest(k=k),patch.dict(obj,{k:v}),self.assertRaises(ValueError):
                    audit()
            del files[path]
            with self.assertRaises(KeyError):
                audit()
