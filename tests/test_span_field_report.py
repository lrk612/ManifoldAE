"""Small self-contained pairing tests. No checkpoints or archived run needed."""
from hashlib import sha256
from pathlib import Path
from struct import pack
import sys
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import span_field_report as sf


class TestSpanFieldReport(unittest.TestCase):
    def test_endpoint_and_interpolations(self):
        meta = dict.fromkeys(sf.META,'')
        meta.update(name='ks',k='4',seed='11',phase='diffusion')
        path = dict(meta,frames='4',switches='1',both_ok='1',owner_fail='0',arc_delta_max='.01')
        score = dict(path,owner=sha256(pack('<4q',0,0,1,1)).hexdigest(),
                     inside='1',safe='1',worst_error='.03')
        edges = []
        for policy in ('line','hermite'):
            e = dict(meta,policy=policy,index='1',left='0',right='1',changes='1',
                     endpoint_error='.03',endpoint_gap='.01',endpoint_ok='1',endpoint_in_band='1',
                     owner_fail='0',fail_in_band='0',arc_delta='.01',third='0',unresolved='0',
                     false_handoff='0',tie_fail='0',tie_gap='.02',width='.1',tie_error='.03')
            for k in ('changes','unresolved','third','false_handoff','tie_fail'):
                path[policy+'_'+k] = e[k]
            path.update({policy+'_tie_gap_max':'.02',policy+'_width_min':'.1',policy+'_tie_error_max':'.03'})
            edges.append(e)
        self.assertEqual(list(sf.path_cases(path,edges,score)),edges)
        with self.assertRaises(ValueError):
            list(sf.path_cases(path,edges,dict(score,owner='wrong')))
        with self.assertRaises(ValueError):
            list(sf.path_cases(path,edges,dict(score,safe='0')))
        edges[1]['tie_gap'] = '.04'
        with self.assertRaises(ValueError):
            list(sf.path_cases(path,edges,score))

    def test_sampling_ids_and_means(self):
        row = dict(name='ks',seed='11',arm='frozen',k='4',d='2',weight='w',clock='.1',alpha='.5',
                   adapt_steps='5000',trajectory='x',frames='1313',switches='8',both_ok='7',
                   unavailable='1',failed='1',n_test='1000',worst_error='.1',projected_floor='0',
                   retained='1',soft_nrmse='.02',hard_nrmse='.03',soft_delta='0',hard_delta='0')
        base = dict(row,phase='diffusion',projection='p',observations='o')
        q = sf.key(base,sf.KEY)
        fields = {q+('frozen','fitted'):dict(row,soft='.02',hard='.03')}
        reference,batch = [],[]
        for j,d in enumerate(sf.DRAW):
            for mode in ('soft','hard'):
                common = dict(n='192',n_truth='192',steps='100',readout=mode,draw=d,
                              initial='z'+d,noise64='p'+d,target='t')
                reference.append(dict(base,**common))
                batch.append(dict(row,w1=str(j+1+(mode=='hard')),**common))

        def load(path):
            return {'echo_basis_draws.csv':reference,'samples.csv':batch,'scores.csv':[dict(row)]}[path.name]

        def collect():
            return sf.draws(Path('example'),{q:base},fields)

        with patch.multiple(sf,DIMS={'ks':2},SEEDS=('11',),ARMS=('frozen',),rows=load):
            models,samples = collect()
            self.assertEqual([models[0][k] for k in ('soft_w1','hard_w1')],[2.,3.])
            self.assertEqual(len(samples),6)
            batch[1]['noise64'] = 'wrong'
            with self.assertRaises(ValueError):
                collect()
            batch[1] = batch[0]
            with self.assertRaises(ValueError):
                collect()

    def test_support_counts(self):
        r = dict(name='ks',frames='100',covered='98',overlap='18',double_ok='16',unavailable='2',
                 failed='3',switches='10',both_ok='8',inside='9',safe='7',worst_left='94',worst_error='.21')
        sf.support(r)
        for bad in (dict(safe='6'),dict(double_ok='19'),dict(covered='100'),dict(worst_left='99')):
            with self.assertRaises(ValueError):
                sf.support(dict(r,**bad))
