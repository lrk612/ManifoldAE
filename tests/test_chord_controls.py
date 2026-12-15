"""Exercise the control collector with copies of matched reference cells."""
from collections import defaultdict
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import chord_controls as audit


class TestChordControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = {f.stem[5:]:audit.take(f) for f in (ATLAS/'results').glob('join_*.csv')}

    def surface(self,path,**meta):
        kind = path.stem.split('_')[-1]
        if kind=='fit':
            kind = 'training'
        arm = meta.pop('arm',None)
        source = audit.subset(self.old[kind],arm='difference',**meta)
        return [dict(r,arm=a) for a in ([arm] if arm else audit.ARMS) for r in source]

    def test_surface_has_both_mesh_sizes_and_rejects_a_moved_gate(self):
        out = defaultdict(list)
        with patch.object(audit,'take',side_effect=self.surface):
            audit.surface(Path(),out,self.old,'circle',11)
        self.assertEqual([len(out[k]) for k in ('surface_training','geometry','domain','surface_samples')],
                         [3,3,12,12])
        def changed(path,**meta):
            data = self.surface(path,**meta)
            if path.name.endswith('_fit.csv'):
                data[0]['gate'] = 'different'
            return data
        with patch.object(audit,'take',side_effect=changed),self.assertRaisesRegex(ValueError,'gate'):
            audit.surface(Path(),defaultdict(list),self.old,'circle',29)

    def ks(self,path,**meta):
        kind = path.stem.split('_')[-1]
        base = meta.pop('base',None)
        old = self.old['contacts' if kind=='contacts' else 'ks_'+kind]
        source = audit.subset(old,arm='difference',**meta)
        new = [dict(r,arm=a) for a in audit.ARMS for r in source]
        if base:
            return [dict(r,base=base) for r in new]
        if kind in ('flow','samples') and meta['mode']=='diffusion':
            new.extend(dict(r,arm=a+'_cal') for a in audit.ARMS
                       for r in audit.subset(old,arm='calibrated',**meta))
        return audit.subset(old,arm='start',**meta)+new

    def test_ks_excludes_start_and_calibrates_diffusion_only(self):
        out = defaultdict(list)
        with patch.object(audit,'take',side_effect=self.ks):
            for mode in ('clean','diffusion'):
                audit.ks(Path(),out,self.old,11,mode)
        self.assertEqual([len(out[k]) for k in ('ks_training','ks_flow','ks_samples','ks_contacts')],
                         [6,9,36,48])
        self.assertTrue(all(r['arm']!='start' for g in out.values() for r in g))
        self.assertTrue(all(r['mode']=='diffusion' for r in out['ks_samples']))

    def test_unpaired_or_duplicate_noise_is_rejected(self):
        g = audit.subset(self.old['ks_samples'],arm='start',seed=11,mode='diffusion')
        for altered in (g[1:]+[g[1]],[dict(g[0],initial='wrong'),*g[1:]]):
            with self.assertRaises(ValueError):
                audit.samples(altered,g,'readout','ks')
