"""Check both new arms against the same Difference cells as the original controls."""
from collections import defaultdict
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import chord_controls as audit


class TestChordAimControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = {f.stem[5:]:audit.take(f) for f in (ATLAS/'results').glob('join_*.csv')}

    def cells(self,path,**meta):
        # Reuse measurements only as fixtures; no new training or generation.
        if path.parent==Path('ref'):
            return self.old[path.stem[5:]]
        kind = path.stem.split('_')[-1]
        ks = 'mode' in meta
        folder = 'KS' if ks else {'fit':'Surface','samples':'Draw'}.get(kind,'Mesh')
        self.assertEqual(path.parts[0],'chordAim'+folder)
        if kind=='fit':
            kind = 'training'
        key = 'ks_'+kind if ks and kind!='contacts' else kind
        arm = meta.pop('arm',None)
        meta.pop('base',None)
        old = audit.subset(self.old[key],**meta)
        arms = [arm] if arm else ['aim','coupled']
        rows = [dict(r,arm=a) for a in arms for r in audit.subset(old,arm='difference')]
        if ks and kind!='training':
            if kind in ('flow','samples') and meta['mode']=='diffusion':
                rows.extend(dict(r,arm=a+'_cal') for a in arms for r in audit.subset(old,arm='calibrated'))
            rows.extend(audit.subset(old,arm='start'))
        return rows

    def test_new_tables_are_separate_and_complete(self):
        out = defaultdict(list)
        with patch.object(audit,'take',side_effect=self.cells):
            audit.aim_controls(Path(),out,Path('ref'))
        counts = dict(surface_training=40,geometry=40,domain=160,surface_samples=180,
                      ks_training=12,ks_flow=18,ks_samples=72,ks_contacts=96)
        self.assertEqual({k:len(v) for k,v in out.items()},{'aim_'+k:n for k,n in counts.items()})
        for k,rows in out.items():
            expected = {'aim','coupled'}
            if k in ('aim_ks_flow','aim_ks_samples'):
                expected.update(('aim_cal','coupled_cal'))
            self.assertEqual({r['arm'] for r in rows},expected)

    def test_rejects_an_unpaired_coupled_draw(self):
        def changed(path,**meta):
            rows = self.cells(path,**meta)
            if path.name.endswith('_coupled_samples.csv'):
                rows[0]['initial'] = 'different'
            return rows
        with patch.object(audit,'take',side_effect=changed),self.assertRaisesRegex(ValueError,'initial'):
            audit.aim_controls(Path(),defaultdict(list),Path('ref'))
