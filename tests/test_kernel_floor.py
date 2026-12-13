"""用已知的多项式图核对有限样本重建下界。"""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1] / 'experiments/atlas'
with patch.object(sys, 'path', [str(ATLAS), *sys.path]):
    from kernel_floor import audit


class KernelFloorTests(unittest.TestCase):
    @staticmethod
    def quadratic_charts():
        # 两条抛物线各自占用三个不同的观测坐标。
        t = torch.linspace(-1,1,41,dtype=torch.double)
        y = torch.stack((t**0,t,t*t),1)
        x = y.new_zeros((82,10))
        x[::2,:3],x[1::2,3:6] = y,y
        return x

    def test_explicit_tensor_power(self):
        x = torch.randn(17,4,dtype=torch.double,generator=torch.Generator().manual_seed(7))
        a = 1.7
        u = torch.cat((x.new_full((len(x),1),a),x),1)
        u = u/u.norm(dim=1,keepdim=True)
        full = torch.einsum('bi,bj,bk->bijk',u,u,u).flatten(1)
        torch.testing.assert_close(full@full.T,(u@u.T)**3)
        row = next(r for r in audit(x,a,1,'cpu') if (r['p'],r['q'])==(1,3))
        tail = torch.linalg.svdvals(full)[8:].square().sum().item()
        self.assertGreater(tail,0.)
        self.assertAlmostEqual(row['rmse_lower']**2,tail*a**2/(3*len(x)),places=10)

    def test_unequal_blocks_and_degree(self):
        # 两块分别有 15、14 个正交点，秩 12 时残余能量为 3+2。
        rows = {(r['p'],r['q']):r for r in audit(torch.eye(29),1.,2,'cpu',block=15)}
        r = rows[1,1]
        self.assertEqual((r['n'],r['blocks'],r['K'],r['R']),(29,2,4,12))
        self.assertAlmostEqual(r['rmse_lower']**2,5/29)
        self.assertEqual(r['bad_lower'],5)
        self.assertEqual(rows[2,2]['R'],60)
        self.assertEqual(rows[2,1]['informative'],0)

    def test_exact_quadratic_fit(self):
        rows = list(audit(self.quadratic_charts(),1.,1,'cpu'))
        self.assertGreater(max(r['rmse_lower'] for r in rows if r['p']==1),0.)
        for r in rows:
            if r['p']>=2:
                self.assertEqual((r['rmse_lower'],r['bad_lower']),(0.,0))

    def test_outlier_count(self):
        x = self.quadratic_charts()
        x[:4,6:] = torch.eye(4)
        bad = [r['bad_lower'] for r in audit(x,1.,1,'cpu',epsilon=.01) if r['p']>=2]
        self.assertGreater(max(bad),0)
        self.assertLessEqual(max(bad),4)

    def test_feasible_reconstruction(self):
        predicted = self.quadratic_charts()
        x = predicted+.03*torch.randn(predicted.shape,generator=torch.Generator().manual_seed(9))
        errors = (x-predicted).norm(dim=1)
        for r in audit(x,.7,1,'cpu',block=32):
            if r['p']>=2:
                self.assertLessEqual(r['rmse_lower'],float(errors.square().mean().sqrt()))
                self.assertLessEqual(r['bad_lower'],int((errors>r['epsilon']).sum()))
