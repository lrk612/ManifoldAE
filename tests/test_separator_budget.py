"""Distance bounds for the linearized halves, and audit sensitivity to missing data."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from separator_budget import LABELS,curves,distances
    from separator_report import check_budget,verify_panel,verify_risk,MODES,METRICS
    from separator_response import describe


class SearchTests(unittest.TestCase):
    def test_parallel_displaced_and_collapsed(self):
        x = torch.tensor([[[[-1.,0.],[0.,0.],[1.,0.]],[[-1.,2.],[0.,2.],[1.,2.]]]])
        torch.testing.assert_close(distances(x,x/2),x.new_tensor([[1.,1./8**.5,.5]]))
        torch.testing.assert_close(distances(x,x*0),x.new_zeros((1,3)))
        torch.testing.assert_close(distances(x,x+4),distances(x,x))

    def test_interior_touch_and_correct_input_parameters(self):
        x = torch.tensor([[[[-1.,0.],[0.,0.],[1.,0.]],[[-1.,2.],[0.,2.],[1.,2.]]]])
        y = x.clone()
        y[0,1,1,1] = -1.
        torch.testing.assert_close(distances(x,y),x.new_zeros((1,3)),rtol=0,atol=1.e-6)
        with self.assertRaises(ValueError):
            distances(x,x[:,:,:2])

    def test_lower_bound_on_sampled_ratios(self):
        g = torch.Generator().manual_seed(42)
        x,y = torch.randn(2,32,2,3,4,dtype=torch.double,generator=g)
        d,lower,upper = distances(x,y).unbind(1)
        def diffs(u):
            t = torch.linspace(0.,1.,21,dtype=u.dtype)
            v = u[:,:,:2,None]*(1-t[:,None])+u[:,:,1:,None]*t[:,None]
            v = v.flatten(2,3)
            return (v[:,1,None]-v[:,0,:,None]).norm(dim=-1)
        num = diffs(y)
        self.assertTrue((d<=num.amin((1,2))+1.e-10).all())
        self.assertTrue((lower<=(num/diffs(x)).amin((1,2))+1.e-10).all())
        self.assertTrue((lower<=upper+1.e-10).all())

    def test_budget_and_exclusion_accounting(self):
        ids = torch.arange(2500)
        q = ids[:,None].expand(-1,len(LABELS)).double()
        rows = curves(dict(all=ids[:0],halo=ids[:4]),dict(inside=ids[:8]),(ids,q))
        for r in rows:
            r['split'] = 's'
            r['denom'] = str(r['denom'])
        check_budget(rows,{},('s',))
        self.assertEqual([r['hits'] for r in rows if r['metric']=='distance'],[2,8,8,2,4,4])
        rows[0]['budget'] += 1
        with self.assertRaises(ValueError):
            check_budget(rows,{},('s',))

    def test_missing_mode_and_inconsistent_risk_counts(self):
        q = torch.tensor([[-.1,-2.],[1.,2.]]*50)
        items = []
        for mode in ('initial',*MODES):
            for part,v in [('random',q),('weak',q[:10])]:
                items.append(dict(split='train',init='grow',mode=mode,subset=part,pool=100,
                                  **describe(v)))
        verify_panel(items,(),'grow',100)
        with self.assertRaises(ValueError):
            verify_panel(items[:-1],(),'grow',100)
        self.assertEqual(items[0]['lost'],50)
        risk = [dict(exclusion=ex,metric=m,early=3,late=22,later_pairs=20,new=18,
                     eligible=90,pool=100,covered=10,hits=7,stratified=5,budget=9)
                for ex in ('all','halo') for m in METRICS]
        verify_risk(risk)
        risk[-1]['covered'] = 12
        with self.assertRaises(ValueError):
            verify_risk(risk)


if __name__=='__main__':
    unittest.main()
