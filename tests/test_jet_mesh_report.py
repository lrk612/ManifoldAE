"""Synthetic mesh controls for the three observation-only cloud objectives."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import jet_mesh_report as audit
    from report import rows


def write(path,data):
    with path.open('w',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


class JetMeshReportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dest = self.root/'results'
        self.folder = self.root/'studyKY/1/circle'
        self.folder.mkdir(parents=True)
        base = dict.fromkeys(sorted(audit.FIELDS),0)
        base.update(name='circle',seed=1,K=2,d=1,n=4096,tag='raw_safe',directions=1,
                    support=4168,sites=4168,overlap=72,ordered_pairs=144,test_pairs=4340973,
                    triple_c1_max='',triple_c1_p95='',hard=.001,soft=.001)
        write(self.root/'direction_mesh.csv',[dict(study='BC',**base)])
        self.scores = [dict(base,tag=t,train_bad=int(t=='cloud_plane')) for t in audit.TAGS]
        self.charts = [dict(study='BC',name='circle',seed=1,K=2,d=1,tag='raw_safe',expert=i,n=n)
                       for i,n in enumerate((2535,2554))]
        write(self.root/'direction_mesh_fit.csv',self.charts)
        self.fits = [dict(tag=t,expert=a['expert'],d=1,points=a['n'],valid=a['n']-1,
                          share=.95,rms=.001,updated=.0009,change=.0002)
                     for a in self.charts for t in audit.CLOUD]

    def collect(self,scores=None,fits=None):
        write(self.folder/'strength.csv',self.fits if fits is None else fits)
        write(self.folder/'metrics.csv',self.scores if scores is None else scores)
        with patch.object(audit,'SEEDS',(1,)),patch.object(audit,'EXPERTS',dict(circle=2)):
            audit.collect(self.root,self.dest,self.root)

    def test_complete_and_unscreened_failures_preserved(self):
        self.collect(self.scores[::-1],self.fits[::-1])
        scores = rows(self.dest/'jet_mesh.csv')
        self.assertEqual([r['tag'] for r in scores],list(audit.TAGS))
        self.assertEqual([int(r['train_bad']) for r in scores],[0,0,1,0])
        fits = rows(self.dest/'jet_mesh_fit.csv')
        self.assertEqual(len(fits),6)
        self.assertEqual({r['tag'] for r in fits},set(audit.CLOUD))
        self.assertTrue(all(r['study']=='KY' and r['name']=='circle' for r in scores+fits))

    def test_metrics_are_paired_and_finite(self):
        for i,change in [(0,dict(hard=.002)),(1,dict(seed=4)),(2,dict(test_pairs=4000000)),
                         (3,dict(normal_rms='nan')),(2,dict(train_bad=10**9)),(1,dict(soft_bad=1))]:
            data = list(self.scores)
            data[i] = dict(data[i],**change)
            with self.subTest(change=change),self.assertRaises(ValueError):
                self.collect(scores=data)

    def test_fits_use_original_points_and_same_local_planes(self):
        for change in (dict(points=2554),dict(valid=2536),dict(valid=1),dict(d=2),
                       dict(share=.94),dict(change=.01),dict(updated='inf'),dict(rms=.00105)):
            fits = list(self.fits)
            fits[1] = dict(fits[1],**change)
            with self.subTest(change=change),self.assertRaises(ValueError):
                self.collect(fits=fits)

    def test_missing_duplicate_or_extra_rows_and_missing_columns(self):
        for key,data in [('scores',self.scores),('fits',self.fits)]:
            short = [dict(r) for r in data]
            for r in short:
                del r['tag']
            for bad in (data[:-1],data+[data[0]],data[:-1]+[data[0]],short):
                with self.subTest(key=key),self.assertRaises(ValueError):
                    self.collect(**{key:bad})
        write(self.root/'direction_mesh_fit.csv',self.charts[:-1])
        with self.assertRaises(ValueError):
            self.collect()


if __name__=='__main__':
    unittest.main()
