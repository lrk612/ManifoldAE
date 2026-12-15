"""Check coverage accounting, the common root search and the held-out readouts."""
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from scipy.sparse import csr_matrix

TESTS = Path(__file__).resolve().parent
ATLAS = TESTS.parent/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),str(TESTS),*sys.path]):
    from test_weave_contacts import crossing,flow_witness
    from echo_edges import build
    import weave_fit
    import weave_parts as parts
    import weave_physical as phy
    import weave_report as report
    import weave_tail as tail
    import weave_union as screen
    import weave_scores as scores


class WeaveAudit(unittest.TestCase):
    def test_one_sided_intervals(self):
        active = torch.zeros(2,3,2,3,dtype=torch.bool)
        active[0,:2,0,1] = True
        probes = torch.zeros(12,2,3,dtype=torch.bool)
        probes[10,0,2] = True
        valid,index,union = screen.screens(active,probes)
        self.assertEqual(index.tolist(),[[0,1],[3,4]])
        self.assertEqual(int(valid.sum()),1)
        self.assertEqual(union.nonzero().tolist(),[[0,0,1],[0,1,1],[1,1,2]])

    def test_shared_intersections(self):
        net,t = crossing()
        def segment(split,i,local):
            return lambda s:np.array([0.,2*s-1,.16] if i else [2*s-1,0.,0.])
        def rhs(time,z):
            side = z[2]>.08
            return np.array([200.*~side,200.*side,np.zeros_like(z[2])])
        t.grid = lambda d:torch.from_numpy(np.stack([[segment(0,i,0)(s) for s in np.linspace(0,1,d+1)]
                                                   for i in (0,2)]))
        x = t.original.flatten(0,1)
        params = {p:x.new_tensor([1.,0.,1.]) for p in screen.POLICIES}
        model = SimpleNamespace(high=x),net,x.new_zeros(64,64),1.,1.,params
        with tempfile.TemporaryDirectory() as d,patch.object(flow_witness,'rhs',rhs), \
                patch.object(phy,'segment',segment),patch.object(screen,'prepare',return_value=model), \
                patch.object(screen,'observations',return_value=t),patch.object(screen,'OUT',Path(d)), \
                patch.object(screen,'table') as save:
            screen.run('weaveUnion','lorenz',1,11,'diffusion',2)
            screens,summary,cases = [r.args[1] for r in save.call_args_list]
        self.assertEqual((len(screens),len(summary),len(cases)),(2,14,2))
        for r in summary:
            self.assertEqual((r['segments'],r['pairs'],r['chords'],r['solved']),(4,2,2,2))
            self.assertEqual(r['union'],1 if r['domain']=='A' else 2)
            self.assertEqual(r['union'],r['confirmed_over10'])

    def test_split_and_memberships(self):
        adj = csr_matrix(np.eye(8,k=1))
        old = np.array([1,1,1,1,1,1,0,1],bool)[:,None]
        new = np.array([1,1,1,0,1,1,1,1],bool)[:,None]
        err = torch.arange(8,dtype=torch.double)[:,None]/100
        owner = torch.zeros(8,dtype=torch.long)
        r, = parts.measure(adj,old,new,err,owner,err,owner)
        self.assertEqual((r['parts'],r['off'],r['same'],r['new'],r['demoted']),(2,3,0,0,3))
        self.assertEqual((r['small'],r['index'],r['bad']),(3,2,0))

    def test_threshold_for_removing_a_shared_chart(self):
        risk = torch.tensor([[.016,.001],[.009,.010]],dtype=torch.double)
        theta = risk.new_tensor([1.,1.,.8])
        prior = risk.new_tensor([[2.,0.],[2.,0.]])
        s = weave_fit.scores(prior,risk,theta)
        r = tail.pair(risk,s,0,risk,theta)
        self.assertTrue(r['original'] and r['shared'])
        self.assertEqual((r['choices'],r['best']),(2,.009))
        theta[1] = r['need']
        t = weave_fit.scores(prior,risk,theta)
        self.assertAlmostEqual(float(t[0,1]-t[0,0]),.5)
        self.assertIsNone(tail.threshold(s,risk*0,0,theta))

    def test_paired_denominators(self):
        n = 16
        x = torch.arange(n).double()[:,None]
        logits = torch.cat((x/5,3-x/5),1)
        result = build(x,2)(torch.ones_like(logits)*.001,logits,logits)
        base = dict(**result,soft=.01,hard=.01,beta=1.,alpha=0.,multiplier=1.,
                    train_n=n,train_overlap=3,train_double_ok=3,test_seed=1,states='id')
        base.update({k:'model' for k in report.MODEL})
        data = [{k:str(v) for k,v in dict(**base,policy=p).items()} for p in weave_fit.POLICIES]
        report.paired(data)
        data[-1]['after_points'] = '0'
        with self.assertRaises(ValueError):
            report.paired(data)

    def test_system_weights(self):
        rec = [dict(mode=m,policy=p,name=name,rec_drop=i,w1_drop=80)
               for p in ('wide','metric') for m in scores.MODES
               for i,name in enumerate(scores.SURFACES+scores.FIELDS)]
        real = [dict(mode=m,arm=p,name=str(i),rec_drop=-10,w1_drop=-100)
                for p in ('wide','metric') for m in scores.MODES for i in range(11)]
        result = list(scores.pool(rec,real))
        self.assertEqual(len(result),16)
        for r in result:
            if r['group']=='synthetic':
                self.assertEqual((r['n'],r['rec_drop'],r['mean_drop']),(10,4.5,42.25))
        with self.assertRaises(ValueError):
            list(scores.pool(rec[:-1],real))
