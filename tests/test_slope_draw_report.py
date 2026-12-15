"""Cross-check SLOPE sampler ledgers without reading model weights."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import slope_draw_report as draw


class TestSlopeDrawReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.refs = draw.references()
        _,fits,archived = cls.refs
        # Stand in for new samples with audited decoder controls on matching noise.
        cls.files = {}
        for tag,trainer in draw.TAGS.items():
            for job in draw.jobs(tag):
                name = draw.stem(job)
                label,arm = name.rsplit('_',1)
                digest = sha256(name.encode()).hexdigest()
                control = label,'decoder'
                if arm=='head':
                    digest = fits[label,arm][0]['weight']
                else:
                    cls.files[Path(trainer)/name/'training.csv'] = [
                        dict(r,update=arm,weight=digest) for r in fits[control]]
                cls.files[Path(tag)/name/'samples.csv'] = [
                    dict(r,base=arm,weight=digest) for r in archived[control][::-1]]

    def collect(self,files):
        def glob(folder,pattern):
            return [p for p in files if p.match(str(folder/pattern))]
        with patch.object(draw,'references',return_value=deepcopy(self.refs)),\
             patch.object(Path,'glob',glob),patch.object(draw,'rows',side_effect=files.__getitem__),\
             patch.object(draw,'table') as output:
            data = draw.collect(Path('.'),Path('dest'))
            self.assertEqual([call.args[0].name for call in output.call_args_list],
                             ['slope_samples.csv','slope_generation.csv'])
            return data

    def test_pool_controls_once(self):
        data = self.collect(self.files)
        stats,raw = data['generation'],data['samples']
        keys = {(r['stem'],r['update']) for r in stats}
        self.assertEqual((len(keys),len(stats),len(raw)),(116,116,696))
        self.assertEqual(len({(r['stem'],r['update'],r['draw'],r['mode']) for r in raw}),696)
        self.assertNotIn(('klein_1_11_diffusion_3','base'),keys)
        self.assertEqual(sum(r['source']=='slopeJDraw' for r in stats),30)
        self.assertEqual(sum(r['source']=='slopeDraw' for r in stats),45)
        for r in stats:
            if r['source']=='slopeJDraw':
                self.assertEqual(r['jet_cohort'],int(r['data_seed']=='1'))
                if not r['jet_cohort']:
                    self.assertEqual(r['update'],'firm')
                base = next(v for v in stats if v['stem']==r['stem'] and v['update']=='decoder')
                self.assertEqual((r['soft_w1'],r['hard_w1']),(base['soft_w1'],base['hard_w1']))

    def test_reject_unpaired_or_unverified(self):
        for tag,arm,key,value in [
                ('slopeDraw','head','weight','c'*64),('slopeJDraw','teacher','initial','a'*64),
                ('slopeDraw','local','base','guard'),('slopeJDraw','firm','hard_delta','1e-5'),
                ('slopeDraw','guard','w1','nan'),('slopeJDraw','identity','switch','.2'),
                ('slopeJet','jet','observations','f'*64),('slopeFit','retain','points','0')]:
            files = self.files.copy()
            path = next(p for p in files if p.parts[0]==tag and p.parent.name.endswith('_'+arm))
            files[path] = deepcopy(files[path])
            files[path][0][key] = value
            with self.subTest(tag=tag,key=key),self.assertRaises(ValueError):
                self.collect(files)

    def test_missing_task(self):
        files = self.files.copy()
        del files[next(p for p in files if p.parts[0]=='slopeJDraw')]
        with self.assertRaises(ValueError):
            self.collect(files)


if __name__=='__main__':
    unittest.main()
