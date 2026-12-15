"""Check paired trajectory, perturbation and generation summaries without run files."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import chord_transfer_report as audit


class TestChordTransferReport(unittest.TestCase):
    def test_reference_requires_matching_physical_trajectories(self):
        old = dict(data_seed='1',seed='1',arm='v7',test_seed=str(audit.TEST),
                   tracks='A',observations='X',parameters='17',switches='2',fail='1',
                   hard='.03',soft='.02')
        held = dict(old,test_seed=str(audit.HOLDOUT),tracks='B')
        out = dict(v7=[dict(old,mode=m,nrmse=old[m]) for m in ('soft','hard')],
                   margin_split=[held],reference=[])
        with patch.object(audit,'take',return_value=[old,held]):
            audit.reference(Path('.'),out,1)
            self.assertEqual(out['reference'],[old,held])
            out['margin_split'] = [dict(held,tracks='C')]
            with self.assertRaisesRegex(ValueError,'tracks'):
                audit.reference(Path('.'),out,1)

    def test_direction_objectives_distinguish_mean_from_difference(self):
        batch = [dict(arm=key) for key in ('local','aim','coupled')]
        audit.coefficients(batch)
        self.assertEqual([(r['endpoint_direction'],r['mean_direction']) for r in batch],
                         [(.0025,0),(0,.0025),(.0025,.0025)])

    def test_partitions_require_both_margins_and_matching_ties(self):
        # Two parent switches inside and one failed child switch outside.
        groups = []
        for g in ('all','parent','child'):
            for d in ('all','inside','outside'):
                parent = 2*int(g!='child' and d!='outside')
                fail = int(g!='parent' and d!='inside')
                n = str(parent+fail)
                groups.append(dict(group=g,domain=d,switch_digest=g+d,switches=n,valid=n,
                                   fail=str(fail),tie_fail='0',across_bad='0',opposed='0',cancelled='0',
                                   velocity_gap_p95='.2',velocity_gap_max='.4',tie_side_p95='.01',tie_side_max='.02'))
        row = dict(groups[0],arm='plane',parent_switches='2',child_switches='1',parent_fail='0',child_fail='1')
        self.assertEqual(audit.partitions(groups,row),('allall','parentall'))
        for bad in (groups[:-1],groups[:-1]+[groups[1]],groups[:-1]+[dict(groups[-1],fail='0')]):
            with self.assertRaises(ValueError):
                audit.partitions(bad,row)
        with self.assertRaisesRegex(ValueError,'velocity_gap_p95'):
            audit.partitions(groups,dict(row,velocity_gap_p95='.3'))

    def test_coefficients_keep_base_and_separate_extra_losses(self):
        expected = dict(residual=(0,'',0,0,0),double=(.01,'',0,0,0),local=(0,'chord',.0025,0,0),
                        plane=(0,'plane',.0025,0,0),tail=(0,'',0,4,.025),guard=(0,'plane',.0025,4,.025))
        rows = [dict(arm=a,secant='.01',derivative='0') for a in expected]
        audit.coefficients(rows)
        fields = ('extra_secant','direction','endpoint_direction','tail_weight','tail_threshold')
        for r in rows:
            self.assertEqual((r['secant'],r['derivative']),('.01','0'))
            self.assertEqual(tuple(r[k] for k in fields),expected[r['arm']])

    def test_consistency_pairs_initialization_and_separates_holdouts(self):
        base = [dict(data_seed=str(d),seed=str(s),mode=m,projection=str(d),trajectories=str(d),
                     observations=str(d),nn='40',ts='.42',initial=str(s),rng=str(s),steps='100000',batch='256')
                for d in audit.DATA[1:] for s in audit.SEEDS for m in audit.MODES]
        split = [dict(data_seed=str(d),test_seed=str(t),tracks=f'{d}/{t}')
                 for d in audit.DATA for t in (audit.KNOWN,audit.TEST,audit.FRESH) if d==1 or t!=audit.KNOWN]
        audit.consistency(dict(base=base,split=split))
        with self.assertRaisesRegex(ValueError,'rng'):
            audit.consistency(dict(base=[dict(base[0],rng='wrong'),*base[1:]],split=split))
        with self.assertRaises(ValueError):
            audit.consistency(dict(base=base,split=[dict(split[0],tracks=split[1]['tracks']),*split[1:]]))

    def test_noise_uses_same_encoder_and_normalized_gain(self):
        key = dict(data_seed='1',seed='11',mode='clean',test_seed=str(audit.TEST))
        split = [dict(**key,arm=a,k=k,hard='.01') for a,k in [('difference','8'),('residual','9')]]
        data = [dict(r,n='20000',hard_clean=r['hard']) for r in split]
        for r in data:
            for part in ('span','complement','full'):
                r[part+'_flips'],r[part+'_tv'] = '5','.01'
            for field in ('h','phase1','hard'):
                r[field+'_span_gain'],r[field+'_complement_gain'],r[field+'_ratio'] = '2','.5','.25'
        out = dict(split=split,noise=[])
        with patch.object(audit,'take',return_value=data):
            audit.noise(Path(),out,1,11,'clean')
        self.assertEqual(out['noise'],data)
        for change in (dict(h_span_gain='1',h_ratio='.5'),dict(hard_ratio='.5'),dict(full_flips='20001')):
            with patch.object(audit,'take',return_value=[data[0],dict(data[1],**change)]),self.assertRaises(ValueError):
                audit.noise(Path(),out,1,11,'clean')

    def test_v7_rejects_unpaired_draws_and_incorrect_readouts(self):
        ref = dict(data_seed='1',test_seed=str(audit.TEST),observations='x',tracks='t')
        samples = [dict(**ref,draw=d,mode=m,initial=d,n='5000',steps='100') for d,m in sorted(audit.PAIRS)]
        out = dict(split=[ref],training=[ref],samples=samples,v7=[])
        rows = [dict(r,w1='.1',nrmse='.01',soft_delta='0',hard_delta='0') for r in samples]
        with patch.object(audit,'take',return_value=rows):
            audit.v7(Path(),out,1)
        self.assertEqual(out['v7'],rows)
        for bad in (rows[1],dict(rows[0],initial='wrong'),dict(rows[0],soft_delta='.01')):
            with patch.object(audit,'take',return_value=[bad,*rows[1:]]),self.assertRaises(ValueError):
                audit.v7(Path(),out,1)
