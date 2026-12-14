"""Audit the support, repair, and trajectory comparison invariants."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import patch_repair_report as report


def record(**values):
    return {k:str(v) for k,v in values.items()}


def risk():
    r = record(expert=0,roots=1,retained=1,n=5,lost=2,affected=3,top_n=1,top_lost=2)
    for prefix in ('shared','switch','root'):
        r[prefix+'_n'] = '2'
    for prefix in ('shared','switch','root','opposite'):
        r[prefix+'_lost'] = '1'
        r[prefix+'_eligible'] = '3'
    return dict(r,eligible='8')


def pairs():
    return [record(tag=t,expert=0,n=5,pairs=10,before=2,after=2,errors=1,
                   lost=0,rescued=0,new_errors=0,fixed=0) for t in report.TAGS]


class RepairAuditTests(unittest.TestCase):
    def test_large_population_requires_exact_match(self):
        with self.assertRaises(ValueError):
            report.controls({'pairs':211706966},{'pairs':'211706967'})
        report.controls({'soft':'.00500000001'},{'soft':'.00500000000'})

    def test_risk_replays_the_unguarded_secant(self):
        ref = dict(pairs()[0],lost='2')
        self.assertEqual(report.risk_counts([risk()],1,ref)['0']['lost'],'2')
        for patch in [dict(lost='3'),dict(opposite_eligible='5'),dict(root_n='6'),
                      dict(root_eligible='8'),dict(top_n='2'),dict(retained='2')]:
            with self.assertRaises(ValueError):
                report.risk_counts([dict(risk(),**patch)],1,ref)

    def test_training_guard_rejects_balanced_substitutions(self):
        model = {(t,'0'):{'risk':'0'} for t in report.METHODS}
        train = ({'0':risk()},model)
        records = pairs()
        report.paired(records,1,records[0],train)
        for guard in report.GUARDS:
            for swap in [dict(lost='1',rescued='1'),dict(new_errors='1',fixed='1')]:
                q = [dict(r,**swap) if r['tag']==guard else r for r in records]
                # The protected fits need only pass this check *on training*.
                report.paired(q,1,records[0])
                with self.assertRaisesRegex(ValueError,'Training guard'):
                    report.paired(q,1,records[0],train)

    def test_training_risk_matches_recorded_unguarded_loss(self):
        model = {(t,'0'):{'risk':'0'} for t in report.METHODS}
        records = pairs()
        records[1].update(lost='1',after='3')
        with self.assertRaisesRegex(ValueError,'fitted risk'):
            report.paired(records,1,records[0],({'0':risk()},model))

    def test_fit_scaling_is_local_to_the_matching_method(self):
        core = record(expert=0,n=8,d=2,centers=2,contacts=4,ties=1,before=.1)
        fits = [dict(core,tag=t,risk='0',after='.09',deviation='.01',
                     step='.5' if t in report.GUARDS else '1',
                     change='.01' if t in report.GUARDS else '.02') for t in report.METHODS]
        report.fitted(fits,1,2,{'0':core})
        for field,value in [('change','.02'),('risk','1'),('after','.2'),('step','-.5')]:
            with self.assertRaises(ValueError):
                report.fitted([*fits[:3],dict(fits[3],**{field:value})],1,2,{'0':core})
        with self.assertRaises(ValueError):
            report.fitted(fits,1,2,{'0':core},mesh=True)

    def test_direction_count_and_nonfinite_contact_errors(self):
        ref = record(switches=1,brackets=1,hidden=0,multi=0,valid=1,eq_error=0,
                     interrupted=0,failed=1,outside=1,inaccurate=0,soft_bad=0,
                     lost=0,rescued=0,chain_p95=.05)
        # Both directions can fail at a single tie.
        report.contact(dict(ref,failed='2',lost='1',outside='2'),ref)
        for bad in [dict(chain_p95='nan'),dict(outside='0'),dict(soft_bad='2'),
                    dict(brackets='2'),dict(lost='2',rescued='2')]:
            with self.assertRaises(ValueError):
                report.contact(dict(ref,**bad),ref)

    def test_directed_landing_joint_is_union_of_failures(self):
        ref = {'n':'4'}
        for k in ('target','source','joint','accurate','all'):
            for f in ('fail','lost','rescued'):
                ref[k+'_'+f] = '0'
        r = dict(ref,target_fail='1',target_lost='1',joint_fail='1',joint_lost='1',
                 all_fail='1',all_lost='1')
        report.landing(r,ref)
        with self.assertRaisesRegex(ValueError,'failure union'):
            report.landing(dict(r,all_fail='0',all_lost='0'),ref)
