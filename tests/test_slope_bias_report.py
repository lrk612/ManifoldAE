"""Held-out bias diagnostics retain the clean denominators and ordered switch pairs."""
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import slope_bias_report as report


def digest(*parts):
    return sha256(str(parts).encode()).hexdigest()


class TestBiasReport(unittest.TestCase):
    def setUp(self):
        self.files,self.flow = {},[]
        for cloud,seed,phase in product(('1','452001','452002'),('11','17','23'),('diffusion','clean')):
            stem = '_'.join(('lorenz',cloud,seed,phase,'2'))
            folder = Path('raw/slopeBias')/stem
            summary,cases = [],[]
            self.files[folder/'summary.csv'] = summary
            self.files[folder/'cases.csv'] = cases
            for arm in ('base','firm'):
                meta = dict(name='lorenz',stem=stem,data_seed=cloud,seed=seed,phase=phase,
                            trial='2',test_seed='451196',update=arm,weight=digest(stem,arm),
                            states=digest(cloud),k='10')
                counts = dict(n='319850',covered='319850',overlap='12000',double_ok='11999',
                              bad='0',switches='102',inside='95',fail='1',interrupted='2',
                              valid='100',tie_fail='1')
                row = dict(**meta,**counts,grid='16')
                self.flow.extend([row,dict(row,grid='1'),dict(row,test_seed='451190'),
                                  dict(row,update='anchor')])
                for noise in ('none','outside','inside','full'):
                    info = dict(**meta,noise=noise,bias=digest(cloud,noise))
                    if noise=='none':
                        summary.append(dict(**info,**counts,amplitude='0',changed='0',matched='100',
                                       lost='0',added='0',mean='0',p50='0',p95='0',maximum='0',hard='.01'))
                    else:
                        summary.append(dict(info,**dict(counts,switches='103',valid='101'),
                                       amplitude='.01',changed='250',matched='98',lost='2',added='3',
                                       mean='.1',p50='.03',p95='.2',maximum='.25',hard='.025'))
                        cases.append(dict(**info,path='2',src='5',dst='9',frame='1200.5',shifted='1200.25',
                                          absolute='.25',shifted_path='2',shifted_src='5',shifted_dst='9'))
        self.summary,self.cases = list(self.files.values())[:2]

    def collect(self):
        def glob(folder,pattern):
            return [p for p in self.files if p.match(str(folder/pattern))]
        with patch.object(Path,'glob',glob),patch.object(report,'rows',side_effect=self.files.__getitem__),\
             patch.object(report,'table') as writer:
            out = report.collect(Path('raw'),Path('dest'),self.flow)
            self.assertEqual([c.args[0].name for c in writer.call_args_list],
                             ['slope_bias.csv','slope_bias_cases.csv'])
        return out

    def test_complete(self):
        out = self.collect()
        self.assertEqual((len(out['bias']),len(out['bias_cases'])),(144,108))

    def test_summary_integrity(self):
        for i,key,value in [(0,'fail','0'),(0,'changed','1'),(0,'maximum','.1'),
                            (1,'matched','97'),(1,'added','2'),(1,'valid','99'),(1,'states','x'),
                            (1,'weight','x'),(1,'amplitude','.001'),(1,'mean','nan'),
                            (1,'hard','inf'),(1,'p50','.22'),(1,'maximum','1.01')]:
            row = dict(self.summary[i])
            self.summary[i][key] = value
            with self.subTest(key=key),self.assertRaises(ValueError):
                self.collect()
            self.summary[i] = row

    def test_worst_directed_pair(self):
        for key,value in [('shifted_dst','5'),('shifted_src','4'),('shifted_path','1'),
                          ('absolute','.24'),('shifted','1201'),('path','10'),('bias','x')]:
            with self.subTest(key=key),patch.dict(self.cases[0],{key:value}),self.assertRaises(ValueError):
                self.collect()

    def test_cross_model_bias(self):
        # The row pair remains consistent locally, but other models saw another offset.
        self.summary[1]['bias'] = self.cases[0]['bias'] = digest('different')
        with self.assertRaises(ValueError):
            self.collect()

    def test_duplicate_and_missing(self):
        self.flow.append(self.flow[0])
        with self.assertRaises(ValueError):
            self.collect()
        self.flow.pop()
        self.cases.pop()
        with self.assertRaises(ValueError):
            self.collect()


if __name__=='__main__':
    unittest.main()
