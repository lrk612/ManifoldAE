"""Exercise the complete native field manifest without reading checkpoints."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from struct import pack
import sys
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import weave_field_report as report


class TestWeaveFieldReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.refs = report.references()
        scores,samples = cls.refs
        cls.files = {}
        for stem,r in scores.items():
            folder = Path('weaveField')/stem
            records,draws = [],[]
            n = int(r['frames'])
            f = int(r['switches'])-int(r['both_ok'])
            for policy,coeff in [('metric',(1.,0.,1.)),('wide',(2.,1.,.7))]:
                cfg = dict(policy=policy,train_n='4096',beta=str(coeff[0]),alpha=str(coeff[1]),
                           multiplier=str(coeff[2]),theta=sha256(pack('<3d',*coeff)).hexdigest())
                row = dict(r,**cfg,n=str(n),edges=str(n-1),points=str(n+10),bad=r['failed'],
                           covered=str(n-int(r['failed'])),overlap='10',double_ok='0',inside='0',
                           fail=str(f),all_fail=str(f),changed='0')
                for m in report.MODES:
                    row.pop(m+'_w1')
                records.append(row)
                if r['phase']=='diffusion':
                    for m in report.MODES:
                        for i in report.DRAWS:
                            d = dict(samples[stem,i,m],**cfg)
                            if policy=='wide':
                                d['w1'] = str(float(d['w1'])*1.1)
                            draws.append(d)
            cls.files[folder/'scores.csv'] = records
            if draws:
                cls.files[folder/'samples.csv'] = draws[::-1]

    def collect(self,files):
        def glob(folder,pattern):
            return [p for p in files if p.match(str(folder/pattern))]
        with patch.object(report,'references',return_value=self.refs),patch.object(Path,'glob',glob),\
             patch.object(report,'rows',side_effect=lambda p:deepcopy(files[p])):
            return report.collect(Path('.'))

    def test_complete(self):
        data = self.collect(self.files)
        self.assertEqual((len(data['field']),len(data['field_draws'])),(48,144))
        for v in data['field']:
            ref = self.refs[0]['_'.join(v[k] for k in ('name','seed','phase'))]
            for m in report.MODES:
                k = m+'_w1'
                if v['phase']=='clean':
                    self.assertEqual(v[k],'')
                else:
                    self.assertAlmostEqual(v[k],float(ref[k])*(1.1 if v['policy']=='wide' else 1))

    def test_reject_metrics_and_draws(self):
        for filename,i,k,value in [('scores',0,'theta','a'*64),('scores',0,'soft_nrmse','1.'),
                                   ('scores',1,'observations','a'*64),('scores',1,'steps','500'),
                                   ('scores',1,'double_ok','99'),('scores',1,'both_ok','1000'),
                                   ('samples',0,'initial','0'*64),('samples',0,'target','1'*64),
                                   ('samples',0,'n_truth','192'),('samples',0,'noise64','x'),
                                   ('samples',0,'readout','soft'),('samples',-1,'w1','.123')]:
            path = Path('weaveField/cylinder_11_diffusion')/(filename+'.csv')
            files = dict(self.files)
            files[path] = deepcopy(files[path])
            files[path][i][k] = value
            with self.subTest(k=k),self.assertRaises(ValueError):
                self.collect(files)

    def test_reject_missing_or_clean_draws(self):
        files = dict(self.files)
        key = Path('weaveField/ks_11_diffusion/samples.csv')
        files[Path('weaveField/ks_11_clean/samples.csv')] = files[key]
        with self.assertRaises(ValueError):
            self.collect(files)
        files = dict(self.files)
        del files[key]
        with self.assertRaises(ValueError):
            self.collect(files)


if __name__=='__main__':
    unittest.main()
