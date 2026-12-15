"""Independent trajectory, policy, offset and root checks."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

TESTS = Path(__file__).resolve().parent
ATLAS = TESTS.parent/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),str(TESTS),*sys.path]):
    import weave_bias_report as report
    from test_weave_flow_report import fixture as flow


def sample():
    refs = report.unique(flow()[0],('policy','grid'))
    batch,cases = [],[]
    for p in report.POLICIES:
        ref = refs[p,'16']
        for seed,noise in report.DIRECTIONS:
            bias = sha256(bytes(10*64*8) if noise=='none' else (seed+noise).encode()).hexdigest()
            info = dict(ref,scope='one_per_path',noise=noise,bias_seed=seed,bias=bias,
                        amplitude='0' if noise=='none' else '.01')
            peak = '0' if noise=='none' else '.125'
            r = dict(info,matched=ref['valid'],added='0',lost='0',changed='0',mean=peak,p50=peak,
                     p95=peak,maximum=peak,hard='0.012',compound_1x='1',gate_checked=ref['n'])
            batch.append(r)
            if noise!='none':
                cases.append(dict(info,path='0',shifted_path='0',src='0',dst='1',shifted_src='0',
                                  shifted_dst='1',frame='1.',shifted='1.125',absolute=peak))
    return batch,cases,refs


class TestWeaveBiasReport(unittest.TestCase):
    def test_matched_budget(self):
        refs,_ = report.archive()
        labels = report.capacity(refs)
        self.assertEqual(sum(v['matched_k'] for v in labels.values()),12)
        self.assertEqual(sum(v['matched_lineage'] for v in labels.values()),10)
        refs.pop(next(iter(refs)))
        with self.assertRaises(ValueError):
            report.capacity(refs)

    def test_complete(self):
        work = sample()
        report.audit(*work,defaultdict(dict))
        for batch,cases in ((work[0][1:],work[1]),(work[0],work[1]+work[1][:1])):
            with self.assertRaises(ValueError):
                report.audit(batch,cases,work[2],defaultdict(dict))

    def test_collect(self):
        refs,old = report.archive()
        records = {}
        for stem,model in refs.items():
            batch,cases,baseline = sample()
            common = {k:model[k] for k in ('data_seed','seed','phase','trial','k','parents',
                                           'weight','observations','stem')}
            for v in batch+cases+list(baseline.values()):
                v.update(common)
            records[stem] = batch,cases,list(baseline.values())
        def read(path):
            a,b,c = records[path.parent.name]
            if path.parent.parent.name=='weaveFlow':
                return c
            return a if path.name=='summary.csv' else b
        with patch.object(report,'archive',return_value=(refs,old)),patch.object(report,'rows',read), \
                patch.object(Path,'glob',return_value=[Path(s)/'file' for s in refs]):
            result = report.collect(Path('raw'))
        self.assertEqual(len(result['bias']),252)
        self.assertEqual(len(result['bias_cases']),216)
        self.assertEqual(sum(r['matched_k'] for r in result['bias']),12*14)

    def test_pairs_and_hashes(self):
        for n,f,v in [(0,'root_hash','f'*64),(0,'bias','f'*64),(0,'gate_checked','317150'),
                      (0,'root_checked','39'),(0,'changed','2'),(1,'scope','shared'),
                      (1,'beta','2'),(1,'bias_seed','9707'),(1,'bias','1'*64),(1,'states','f'*64),
                      (1,'added','1'),(1,'matched','3'),(1,'tie_fail','0'),(1,'all_fail','0')]:
            data = sample()
            data[0][n][f] = v
            with self.subTest(field=f),self.assertRaises(ValueError):
                report.audit(*data,defaultdict(dict))

    def test_worst_case(self):
        for f,v in [('path','1'),('shifted_dst','2'),('absolute','.5'),('bias','a'*64),
                    ('shifted','1.5'),('alpha','13')]:
            data = sample()
            data[1][0][f] = v
            with self.subTest(field=f),self.assertRaises(ValueError):
                report.audit(*data,defaultdict(dict))
