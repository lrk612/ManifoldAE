"""Synthetic chart grids for paired replay, fit consistency and weighted statistics."""
from itertools import product
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import jet_audits as audit
    from report import rows


def source(path):
    job,case = path.parents[1].name[5:],path.parent.name
    fits = job in ('KB','KC','KN')
    plane = job in ('KN','KQ','KU')
    tags = ('base','cross','plane','plane_anchor') if plane else (
        'base','field','tangent','coupled','anchor')
    if not fits and not plane:
        tags += ('inner','guided')
    splits = ('train',) if fits or job in ('KJ','KU') else (
        ('standard','bursts','val_bursts') if case.startswith('ks') else ('20270808','20270815'))
    result = []
    for s,k,tag in product(splits,range(audit.CASES[case]),tags):
        n = 4+2*k
        fail = int(k==0 and tag in ('field','plane'))
        error = (.03 if k==0 else .02)+.01*fail
        drift = .017*fail
        if fits:
            if job=='KC' and fail:
                error = .031  # No independent replay for the linear interpolant.
            r = dict(degree=1 if job=='KC' else 5,expert=k,tag=tag,points=n,edges=3,
                     neighbors=2,change=drift,drift=drift,error=error,speed=.2,
                     observed=.31 if job=='KC' else .3,variation=.07,tangent=.2)
            if plane:
                r.update(cross=.01,valid=2,share=.6)
        else:
            r = dict(split=s,expert=k,tag=tag,points=n,point_before=0,point_after=fail,
                     point_lost=fail,point_rescued=0,rms=error,maximum=.06 if fail else error,
                     drift=drift,pairs=n*(n-1)//2,before=1,after=1,lost=fail,rescued=fail)
        result.append({f:str(v) for f,v in r.items()})
    return result


class JetAuditsTests(unittest.TestCase):
    def test_all_cases_and_replay_losses_in_training(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(audit,'rows',source):
            dest = Path(folder)/'result'
            summary,fits = audit.collect(Path('synthetic'),dest)
            self.assertEqual((len(summary),len(fits)),(140,546))
            self.assertEqual(len(rows(dest/'jet_audit.csv')),140)
            self.assertEqual(len(rows(dest/'jet_fit.csv')),546)
        train = {r['tag']:r for r in summary if (r['case'],r['split'])==('ks','train')}
        self.assertEqual(len(train),10)
        for tag in ('field','plane'):
            r = train[tag]
            self.assertEqual([r[f] for f in ('points','pairs','active','worse')],[28,94,4,1])
            self.assertEqual([r[f] for f in ('point_lost','point_rescued','lost','rescued')],[1,0,1,1])
            self.assertAlmostEqual(r['rms'],((4*.04**2+24*.02**2)/28)**.5)
            self.assertAlmostEqual(r['drift'],.017*(4/28)**.5)
            self.assertEqual(r['maximum'],.06)
        by_job = {r['job']:r for r in fits if r['case']=='l8' and r['expert']==0 and
                  r['tag'] in ('field','plane')}
        self.assertEqual(by_job['KC']['error'],.031)
        self.assertEqual(by_job['KB']['error'],.04)
        self.assertEqual([by_job['KB'][k] for k in ('cross','share','valid')],['','',''])
        self.assertEqual([by_job['KN'][k] for k in ('cross','share','valid')],[.01,.6,2])

    def reject(self,job,edit):
        def changed(path):
            data = source(path)
            if path.parents[1].name=='study'+job:
                edit(data)
            return data
        with patch.object(audit,'rows',changed),patch.object(audit,'table') as table:
            with self.assertRaises(ValueError):
                audit.collect(Path('synthetic'),Path('.'))
            table.assert_not_called()

    def test_missing_duplicate_or_malformed_rows(self):
        for job in ('KB','KC','KN','KF','KJ','KQ','KU'):
            for edit in (lambda a:a.pop(),lambda a:a.append(a[0]),lambda a:a[0].pop('points')):
                with self.subTest(job=job):
                    self.reject(job,edit)

    def test_references_counts_nonfinite_values_and_fit_disagreement(self):
        for job,index,edits in [
                ('KF',0,[dict(maximum='.031')]), # feasible by itself, changed vs KQ
                ('KU',0,[dict(maximum='.031')]),
                ('KJ',1,[dict(lost='0'),dict(rms='nan'),dict(points='5')]),
                ('KQ',2,[dict(point_after='0'),dict(drift='inf')]),
                ('KC',0,[dict(error='.0301'),dict(degree='5'),dict(tangent='-1')]),
                ('KB',1,[dict(error='.041'),dict(drift='.018'),dict(observed='.31')]),
                ('KN',0,[dict(speed='.201'),dict(share='nan'),dict(valid='4')]),
                ('KN',2,[dict(error='.041'),dict(drift='.018'),dict(cross='-1')])]:
            for values in edits:
                with self.subTest(job=job,values=values):
                    self.reject(job,lambda a:a[index].update(values))


if __name__=='__main__':
    unittest.main()
