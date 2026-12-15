"""Paired statistics and ledger rejection tests with real archive identities."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from struct import pack
import sys
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import weave_draw_report as report


class TestWeaveDrawReport(unittest.TestCase):
    def test_sample_sd_rounding(self):
        # Variance 37/3. The two Python versions differ by one ULP in stdev.
        self.assertEqual(report.sample_sd([1.,4.,8.]),3.5118845842842465)
        self.assertEqual(report.sample_sd([0.,0.,0.]),0.)

    @classmethod
    def setUpClass(cls):
        cls.models,cls.noise = report.references()
        cls.label = next(iter(cls.models))
        cls.files = {}
        theta = dict(metric=(1.,0.,1.),gain=(2.,0.,1.),tilt=(3.,0.,1.),relative=(1.,1.,1.),
                     graph=(2.,1.,1.),wide=(1.,1.,.8),full=(2.,1.,.7))
        for label,ref in cls.models.items():
            fitted = []
            for policy,t in theta.items():
                meta = dict(ref,policy=policy,beta=str(t[0]),alpha=str(t[1]),multiplier=str(t[2]))
                fitted.append(meta)
                records = []
                for i,draw in enumerate(report.DRAWS):
                    for mode in report.MODES:
                        base = (1. if mode=='soft' else 4.)+i
                        value = base if policy=='metric' else base+(i-2)*.25
                        records.append(dict(meta,theta=sha256(pack('<ddd',*t)).hexdigest(),
                            base=policy,arm='tempered',steps='100',n='5000',learned='4096',
                            recalibrated='1',initial=cls.noise[draw],mode=mode,draw=draw,
                            soft_delta='1e-15',hard_delta='0',w1=str(value)))
                if policy!='metric':
                    records.reverse()
                cls.files[Path('weaveDraw')/(label+'_'+policy)/'samples.csv'] = records
            cls.files[Path('weaveStudy')/label/'summary.csv'] = fitted

    def collect(self,files):
        def glob(folder,pattern):
            return [p for p in files if p.match(str(folder/pattern))]
        with patch.object(report,'references',return_value=(self.models,self.noise)),\
             patch.object(report,'rows',side_effect=files.__getitem__),patch.object(Path,'glob',glob):
            return report.collect(Path('.'))

    def test_complete_with_reversed_draws(self):
        data = self.collect(self.files)
        self.assertEqual((len(data['samples']),len(data['draws'])),(1008,336))
        key = lambda r:(r['stem'],r['policy'],r['mode'])
        index = {key(r):r for r in data['draws']}
        self.assertEqual(len(index),336)
        for mode,y in [('soft',2.),('hard',5.)]:
            base = index[self.label,'metric',mode]
            self.assertEqual((base['delta'],base['delta_sd'],base['w1_sd']),(0.,0.,1.))
            v = index[self.label,'full',mode]
            self.assertEqual((v['w1'],v['metric_w1'],v['relative']),(y-.25,y,-.25/y))
            self.assertEqual((v['repeats'],v['wins'],v['delta_sd'],v['w1_sd']),(3,2,.25,1.25))
            self.assertEqual((v['delta_min'],v['delta_max']),(-.5,0.))

    def test_bad_protocol(self):
        path = Path('weaveDraw')/(self.label+'_full')/'samples.csv'
        for k,value in [('weight','a'*64),('observations','f'*64),('theta','1'*64),
                        ('beta','2.1'),('switch','.88'),('parameters','1'),('w1','nan'),
                        ('n','4999'),('steps','99'),('soft_delta','1e-7'),('hard_delta','-1e-12')]:
            files = dict(self.files)
            files[path] = [dict(v,**{k:value}) for v in self.files[path]]
            with self.subTest(k=k),self.assertRaises(ValueError):
                self.collect(files)

    def test_invalid_pairing_and_study(self):
        path = Path('weaveDraw')/(self.label+'_metric')/'samples.csv'
        study = Path('weaveStudy')/self.label/'summary.csv'
        for p,k,value in [(path,'initial','0'*64),(path,'draw','9571'),(path,'mode','hard'),
                          (study,'multiplier','.75'),(study,'weight','3'*64)]:
            files = dict(self.files)
            files[p] = deepcopy(files[p])
            files[p][0][k] = value
            with self.subTest(k=k),self.assertRaises(ValueError):
                self.collect(files)
        del files[path]
        with self.assertRaises(ValueError):
            self.collect(files)


if __name__=='__main__':
    unittest.main()
