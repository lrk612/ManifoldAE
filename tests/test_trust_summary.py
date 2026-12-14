"""Full-grid checks for paired, domain-weighted point and secant audits."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import trust_summary as audit


def block(tags,splits=('train',)):
    data = []
    for s in splits:
        for k,n,rms,peak in [(0,2,.03,.03),(1,4,.04,.06),(2,0,0.,0.)]:
            for t in tags:
                a = int(k==1)
                r = dict(split=s,expert=k,tag=t,points=n,point_before=a,point_after=a,
                         point_lost=0,point_rescued=0,rms=rms,maximum=peak,drift=0.,
                         pairs=n*(n-1)//2,before=a,after=a,lost=0,rescued=0)
                if k==1 and t=='project':
                    r.update(rms=.03,maximum=.045,drift=.01,point_after=0,point_rescued=1,
                             after=0,rescued=1)
                data.append({f:str(v) for f,v in r.items()})
    return data


def results(a,b,s='train'):
    return {r['tag']:r for r in audit.paired(a,b,(s,),3)}


class TrustSummaryTests(unittest.TestCase):
    def test_grid_pools_squared_errors_by_support(self):
        def source(path):
            study = path.parents[1].name
            splits = ('train',) if study in ('studyJA','studyJD') else audit.KS
            return block(audit.OLD if study in ('studyJA','studyJB') else audit.NEW,splits)
        with patch.object(audit,'rows',source),patch.object(audit,'CASES',{'ks':3}):
            rows = audit.summary(Path('out'))
        self.assertEqual(len(rows),4*6)
        a = {r['tag']:r for r in rows if r['split']=='train'}
        self.assertAlmostEqual(a['base']['rms'],((2*.03**2+4*.04**2)/6)**.5)
        r = a['project']
        self.assertEqual((r['active'],r['points'],r['pairs'],r['worse']),(2,6,7,0))
        self.assertEqual((r['point_rescued'],r['rescued'],r['maximum']),(1,1,.045))
        self.assertAlmostEqual(r['drift'],.01*(4/6)**.5)

    def test_bad_inputs_and_changed_controls(self):
        a,b = block(audit.OLD),block(audit.NEW)
        results(a,b[::-1])
        for bad in (b[:-1],b+[b[0]],b[1:]+[dict(b[0],rms='.029')]):
            with self.assertRaises(ValueError):
                results(a,bad)
        for edit in (dict(pairs='0'),dict(before='1',after='1'),dict(point_rescued='1'),
                     dict(lost='1'),dict(drift='inf'),dict(maximum='nan'),dict(points='-1')):
            with self.subTest(edit=edit),self.assertRaises(ValueError):
                results(a,[b[0],dict(b[1],**edit),*b[2:]])

    def test_training_guards_apply_to_every_chart_even_if_global_rms_falls(self):
        a,b = block(audit.OLD),block(audit.NEW)
        for k in (2,3):  # ray and project
            for edit in (dict(rms='.031',maximum='.031',drift='.001'),
                         dict(lost='1',after='1',drift='.001'),
                         dict(point_lost='1',point_after='1',maximum='.051',rms='.04',drift='.03')):
                with self.subTest(k=k,edit=edit),self.assertRaises(ValueError):
                    results(a,b[:k]+[dict(b[k],**edit)]+b[k+1:])
        b[3].update(rms='.030000000001',maximum='.030000000001',drift='.000000000001')
        self.assertEqual(results(a,b)['project']['worse'],0)

    def test_keep_heldout_losses_without_net_change(self):
        a,b = [block(tags,('standard',)) for tags in (audit.OLD,audit.NEW)]
        b[6].update(lost='1',rescued='1',point_lost='1',point_rescued='1',rms='.041',drift='.02')
        r = results(a,b,'standard')['ray']
        self.assertEqual((r['worse'],r['lost'],r['rescued'],r['point_lost'],r['point_rescued']),
                         (1,1,1,1,1))


if __name__=='__main__':
    unittest.main()
