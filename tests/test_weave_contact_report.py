"""Paired contacts on held-out trajectories, including policies with no ODE witnesses."""
from hashlib import sha256
from pathlib import Path
from struct import pack
import sys
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import weave_contact_report as audit


def empty(train,ref,policy):
    e = 19990
    pairs = e*(e-1)//2-19980
    k = int(ref['k'])
    beta,alpha,mult = 1.,0.,.8 if policy in ('wide','full') else 1.
    meta = {q:ref[q] for q in audit.PLAN}
    return dict(**meta,k=str(k),test_seed='451198',tracks=sha256(train['data_seed'].encode()).hexdigest(),
                observations=train['observations'],radius=train['radius'],weight=ref['weight'],
                lineage=ref['parents'],policy=policy,beta=str(beta),alpha=str(alpha),multiplier=str(mult),
                theta=sha256(pack('<3d',beta,alpha,mult)).hexdigest(),
                n='20000',edges=str(e),points='20000',covered='20000',segments=str(e),
                skipped_segments=str((k-1)*e),pairs=str(pairs),skipped_pairs=str((k-1)*pairs),
                unrefined_pairs=str(pairs),both_max='',ode_confirmed_max='',ode_top_max='',
                **dict.fromkeys(('bad overlap double_ok unavailable switches inside fail parent_switches '
                    'child_switches parent_fail child_fail all_fail safe both_ok chords roots rejected '
                    'hermite distance over05 over10 top top_distance top_over05 top_over10 ode_checked '
                    'ode_unchecked ode_confirmed ode_top ode_promoted ode_demoted ode_confirmed_over05 '
                    'ode_confirmed_over10 ode_confirmed_forced ode_top_over05 ode_top_over10 ode_top_forced').split(),'0'))


def add_root(r):
    r.update(chords='1',roots='1',hermite='1',over05='1',over10='1',distance='.12',
             unrefined_pairs=str(int(r['pairs'])-1),ode_checked='1',ode_confirmed='1',ode_top='1',
             ode_promoted='1',ode_top_max='.11',ode_confirmed_max='.11')
    v = dict({k:r[k] for k in audit.META},expert='0',parent='0',first='1',second='7',u='.2',v='.9',
             code_gap='0',distance='.12',both_top='0',confirmed='1',confirmed_top='1',
             worst_confirmed='1',worst_confirmed_top='1')
    for level in ('ode_top','ode_confirmed'):
        for f in ('over05','over10','forced'):
            r[level+'_'+f] = '1'
    for level in ('dense','restart'):
        data = dict(owner_a='0',owner_b='0',valid='1',both_top='1',u='.21',v='.91',distance='.11',
                    code_gap='0',angle='.3',decoded='0',margin_a='.5',margin_b='.5',error_a='.05',error_b='.06')
        v.update({level+'_'+k:value for k,value in data.items()})
    return v


class TestWeaveContactReport(unittest.TestCase):
    def setUp(self):
        self.models = audit.archive()
        self.paths = [Path('weaveContact')/stem for stem in self.models]
        self.files = {path/'summary.csv':[empty(*self.models[path.name],p) for p in audit.POLICIES]
                      for path in self.paths}
        self.group = self.files[self.paths[0]/'summary.csv']

    def collect(self):
        with patch.object(audit,'archive',return_value=self.models), \
                patch.object(Path,'iterdir',return_value=self.paths),patch.object(Path,'is_dir',return_value=True), \
                patch.object(Path,'is_file',lambda p:p in self.files),patch.object(audit,'rows',self.files.__getitem__):
            return audit.collect(Path('.'))

    def test_complete_cohort_without_cases(self):
        out = self.collect()
        self.assertEqual({k:len(v) for k,v in out.items()},dict(contact=126,roots=0,seams=0))
        for change in (dict(policy='gain'),dict(edges='20000'),dict(skipped_pairs='0'),
                       dict(covered='19999'),dict(weight='a'*64),dict(test_seed='451195'),
                       dict(theta='b'*64),dict(tracks='a'*64),dict(ode_confirmed_max='.1')):
            with patch.dict(self.group[0],change),self.assertRaises(ValueError):
                self.collect()
        self.paths.pop()
        with self.assertRaises(ValueError):
            self.collect()

    def test_promoted_top_and_denominators(self):
        r = self.group[0]
        v = add_root(r)
        with self.assertRaises(ValueError):
            self.collect()
        self.files[self.paths[0]/'contacts.csv'] = [v]
        root, = self.collect()['roots']
        self.assertEqual(root['worst_candidate'],1)
        self.assertEqual(root['worst_top'],0)
        for change in (dict(restart_v='.92'),dict(dense_angle='0'),dict(dense_valid='0'),
                       dict(restart_margin_a='.2'),dict(worst_confirmed_top='0'),dict(restart_error_a='.01'),
                       dict(policy='full'),dict(weight='b'*64)):
            with patch.dict(v,change),self.assertRaises(ValueError):
                self.collect()
        for change in (dict(ode_top_max='.12'),dict(ode_promoted='0'),dict(ode_top_forced='0'),
                       dict(ode_top_over10='0'),dict(ode_unchecked='1')):
            with patch.dict(r,change),self.assertRaises(ValueError):
                self.collect()

    def test_widest_gate_cannot_change_top1(self):
        with patch.dict(self.group[-1],bad='1'),self.assertRaises(ValueError):
            self.collect()
        self.group[-3]['alpha'] = '1.'
        self.group[-3]['theta'] = sha256(pack('<3d',1.,1.,1.)).hexdigest()
        with self.assertRaises(ValueError):
            self.collect()

    def test_same_test_edges_as_study(self):
        batch = []
        for r in self.group:
            metrics = {'after_'+k:r[k] for k in ('points','covered','overlap','double_ok',
                                                  'bad','switches','inside','fail')}
            batch.append(dict(r,tracks='10',all_after_fail='0',after_worst='0.',**metrics))
        self.files[Path('weaveStudy')/self.paths[0].name/'summary.csv'] = batch
        self.collect()
        for bad in [dict(after_covered='19999'),dict(after_worst='.03'),dict(all_after_fail='1')]:
            with patch.dict(batch[0],bad),self.assertRaises(ValueError):
                self.collect()

    def test_seams_with_wrong_chart_family(self):
        r = self.group[0]
        r.update(switches='1',parent_switches='1',both_ok='1',both_max='.04')
        v = dict({k:r[k] for k in audit.META},src='0',dst='1',src_parent='0',dst_parent='1',
                 path='2',index='3',both='.04',safe='0',inside='0')
        self.files[self.paths[0]/'seams.csv'] = [v]
        self.assertEqual(self.collect()['seams'][0]['rank'],1)
        with patch.dict(v,dst_parent='0'),self.assertRaises(ValueError):
            self.collect()
