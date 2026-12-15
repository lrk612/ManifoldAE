"""Test all eleven archived budgets, the matched noise and the prior-relative percentages."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import weave_series_report as report


def fixture(name,old,draws):
    scores,samples = [],[]
    for p in report.ARMS:
        param = dict(beta='1',alpha='0',multiplier='1',train_overlap='8')
        if p=='wide':
            param.update(alpha='0.125',multiplier='0.8',train_overlap='10')
        for m in report.MODES:
            ref = old[name,'metric',m]
            n = int(ref['n'])
            scores.append(dict(ref,arm=p,**param,metric_changed='0',metric_better='0',
                               metric_worse='0',rescued='0',damaged='0',bad='3',unavailable='1',
                               covered=str(n-2),overlap='13',double_ok='4',points=str(n+13)))
            for draw in report.DRAWS:
                samples.append(dict(draws[name,'metric',m,draw],arm=p,**param))
    return scores,samples


class TestWeaveSeriesReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old,cls.draws = report.archive()

    def test_collect_all(self):
        data = {}
        for name in report.echo.GROUP:
            r,s = fixture(name,self.old,self.draws)
            data[name] = {'scores.csv':r,'samples.csv':s}
        def read(path):
            return data[path.parent.name][path.name]
        with patch.object(report,'archive',return_value=(self.old,self.draws)), \
                patch.object(report,'rows',read),patch.object(Path,'glob',
                    return_value=[Path(s)/'file' for s in data]):
            result = report.collect(Path('raw'))
        self.assertEqual(len(result['series']),44)
        self.assertEqual(len(result['series_draws']),132)
        for r in result['series']:
            prior = self.old[r['name'],'prior',r['mode']]
            for f in ('full','end','w1'):
                self.assertEqual(r['prior_'+f],prior[f])
            for f,k in [('full','rec_drop'),('w1','w1_drop')]:
                baseline = float(prior[f])
                self.assertAlmostEqual(r[k],100*(baseline-float(r[f]))/baseline)

    def test_reject_unpaired_windows_and_draws(self):
        for batch,field,value in [(0,'weight','a'*64),(0,'inputs','b'*64),(0,'n','10'),
                                  (0,'better','-1'),(0,'full','0.05'),(0,'delta','1e-3'),
                                  (0,'covered','1'),(0,'damaged','1'),(0,'bad','2'),
                                  (1,'noise','old'),(1,'target','wrong'),(1,'draw','0'),
                                  (1,'steps','99'),(1,'w1','0.123')]:
            data = fixture('weather',self.old,self.draws)
            data[batch][0][field] = value
            with self.subTest(field=field),self.assertRaises(ValueError):
                report.audit('weather',*data,self.old,self.draws)

    def test_illegal_coverage(self):
        for field,value in [('metric_better','1'),('rescued','1'),('bad','0'),
                            ('train_overlap','1'),('double_ok','14'),('points','2')]:
            scores,samples = fixture('camel',self.old,self.draws)
            for v in scores+samples:
                if v['arm']=='wide':
                    v[field] = value
            with self.subTest(field=field),self.assertRaises(ValueError):
                report.audit('camel',scores,samples,self.old,self.draws)
