"""Synthetic checks for crossing, nonlinear replay, and overlap accounting."""
from itertools import product
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import trust_report as report


def record(**fields):
    return {k:str(v) for k,v in fields.items()}


def corner(tag,k=0):
    return record(split='standard',tag=tag,expert=k,roots=7,none=1,partial=2,full=4,
                  violated=2,full_violated=1,full_point=2,full_clean=1,
                  code_gap_max=2.e-12,decode_gap_max=3.e-12,ratio_error_max=1.e-10)


def training():
    data,replay = [],[]
    for k in range(2):
        counts = dict(expert=k,points=10+k,point_lost=0,pairs=25,before=3,lost=0)
        ref = .03+.01*k
        replay.append(record(**counts,split='train',tag='base',rms=ref,drift=0,after=3,rescued=0))
        for tag,step,length,cuts,saved in [('budget',1.,.2,0,3),('ray',.25,.05,0,1),
                                          ('project',.5,.08,2,2)]:
            row = dict(counts,tag=tag,after=3-saved,rescued=saved,drift=.002*saved)
            if tag=='budget':
                row.update(point_lost=1,lost=1,after=1)
            new = ref-.001*saved
            data.append(record(**row,rms=ref,updated=new,multiplier=.25,cuts=cuts,step=step,
                               relative=length,variation=.2,updated_variation=.19))
            replay.append(record(**row,split='train',rms=new))
    return data,replay


def evaluation():
    scores = [record(split='standard',tag=t,K=4,d=2,points=1313,edges=1312,support=1316,
                     overlap=3,fixed=3,retained=3,switches=3,added=0,both=2,fail=1,
                     interrupted=1,tie=4,tie_fail=1,shared=6,shared_fail=2,
                     soft_check=0.,noisy_check=1.e-8) for t in report.TAGS]
    overlap = [record(split='standard',part=p,n=n,budget=n,ray=n,project=n)
               for p,n in [('shared',6),('tie',4)]]
    audits = [dict(split='standard',tag=t,points=1316) for t in reversed(report.TAGS)]
    return scores,overlap,audits


class TrustReportTests(unittest.TestCase):
    def test_clean_counts_match_every_possible_overlap_of_two_failure_sets(self):
        # Enumerate actual subsets instead of implementing the report's bounds.
        subsets = [{i for i in range(4) if mask>>i & 1} for mask in range(16)]
        feasible = {(len(a),len(b),4-len(a|b)) for a in subsets for b in subsets}
        data = [corner(t) for t in ('base','project')]
        ref = [dict(r,inside='7') for r in data]
        for a,b,c in product(range(5),repeat=3):
            data[1].update(full_violated=str(a),violated=str(a+1),full_point=str(b),full_clean=str(c))
            rows = report.endpoints(data,ref,['standard'],1)
            with self.subTest(secant=a,point=b,clean=c):
                if (a,b,c) in feasible:
                    self.assertEqual(list(rows)[1]['full_clean'],c)
                else:
                    with self.assertRaises(ValueError):
                        list(rows)

    def test_endpoint_totals_maxima_and_independent_root_counts(self):
        data = [corner(t,k) for k,t in product(range(2),('project','base'))]
        data[0].update(roots='8',partial='3',code_gap_max='4e-12')
        ref = [dict(r,inside=r['roots']) for r in reversed(data)]
        base,projected = report.endpoints(data,ref,['standard'],2)
        self.assertEqual((base['roots'],projected['roots'],projected['full_clean']),(14,15,2))
        self.assertEqual(projected['code_gap_max'],4.e-12)
        for field,value in [('roots',7),('violated',5),('none',0),('decode_gap_max','nan'),
                            ('ratio_error_max',-1)]:
            edited = [dict(data[0],**{field:str(value)}),*data[1:]]
            with self.subTest(field=field),self.assertRaises(ValueError):
                list(report.endpoints(edited,ref,['standard'],2))
        ref[0]['inside'],ref[3]['inside'] = ref[3]['inside'],ref[0]['inside']
        with self.assertRaises(ValueError):
            list(report.endpoints(data,ref,['standard'],2))

    def test_fit_uses_each_experts_independent_replay_and_baseline(self):
        data,replay = training()
        self.assertEqual(report.fits(data,replay[::-1],2),data)
        for field in ('points','point_lost','pairs','before','after','lost','rescued'):
            changed = dict(replay[1],**{field:str(int(replay[1][field])+1)})
            with self.subTest(field=field),self.assertRaises(ValueError):
                report.fits(data,[replay[0],changed,*replay[2:]],2)
        for index,field in [(0,'rms'),(2,'rms'),(3,'drift')]:
            edited = replay.copy()
            edited[index] = dict(replay[index],**{field:str(float(replay[index][field])+1.e-8)})
            with self.subTest(index=index,field=field),self.assertRaises(ValueError):
                report.fits(data,edited,2)
        with self.assertRaises(ValueError):
            report.fits(data,replay[:-1],2)

    def test_shortened_ray_and_projection_metadata(self):
        data,replay = training()
        for index,field,value in [(0,'step',.5),(1,'cuts',1),(1,'relative',.06),
                                  (2,'step',1.1),(2,'multiplier',-1),(2,'updated_variation','inf')]:
            edited = data.copy()
            edited[index] = dict(data[index],**{field:str(value)})
            with self.subTest(index=index,field=field),self.assertRaises(ValueError):
                report.fits(edited,replay,2)

    def test_protected_handoffs_membership_and_per_site_replay(self):
        scores,overlap,audits = evaluation()
        self.assertEqual(report.verify(scores,overlap,audits,['standard'],4),scores)
        for group,i,field,value in [(0,-1,'tie_fail','0'),(0,-1,'shared_fail','1'),
                                    (1,0,'ray','5'),(1,1,'project','3'),(1,0,'n','7'),
                                    (2,0,'points',1313)]:
            args = evaluation()
            args[group][i][field] = value
            with self.subTest(field=field),self.assertRaises(ValueError):
                report.verify(*args,['standard'],4)
        with self.assertRaises(ValueError):
            report.verify(scores,overlap[:1],audits,['standard'],4)


if __name__=='__main__':
    unittest.main()
