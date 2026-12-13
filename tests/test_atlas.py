"""用小型合成数据检验图册学习和几何诊断，无需数据集或模型权重。"""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

ATLAS = Path(__file__).resolve().parents[1] / 'experiments/atlas'
with patch.object(sys, 'path', [str(ATLAS), *sys.path]):
    from core.model import MoE_AE, MoE_BottleneckNet
    from disk import check
    from learn import experts
    from noise import NoiseEncoder, attach, posterior
    from prior import prior
    import domain
    import strip_edge
    from coverage_probe import counts, invert
    import holdout
    from pair_bound import lift, regular
    from edge_cover import split_count
    from scipy.sparse import csr_matrix


class ContinuousChecks(unittest.TestCase):
    @staticmethod
    def linear_gate(axis):
        # softplus(t) - softplus(-t) = t. Use an exactly known separating plane.
        a = np.eye(3)[:,axis]
        w = np.stack((a,-a),axis=1)
        layer = w,np.zeros(2),torch.nn.Softplus(beta=2.)
        final = np.array([[1.,0.],[-1.,0.]]),np.zeros(2)
        return [],[layer,final],[]

    def test_strip_distinguishes_two_physical_arcs(self):
        for axis, expected in [(0,2),(1,1)]:
            rows = list(strip_edge.inspect(self.linear_gate(axis),128,8,.1,4096))
            self.assertTrue(all(r['undecided']==0 for r in rows))
            self.assertTrue(all(r['components']==expected for r in rows))
            self.assertTrue(all(r['edge_pass']==(expected==1) for r in rows))

    def test_sphere_and_wrapped_strip(self):
        for name, expected in [('sphere',1),('torus',0)]:
            with patch.object(domain,'layers',return_value=self.linear_gate(0)):
                audit = list(domain.run(None,name,32,1,.1,12000))
            self.assertEqual([x['radial_pass'] for x in audit],[expected]*4)

    def test_twisted_coordinate_lift(self):
        a = np.array([[31,3],[0,28]])
        b = a[::-1]
        for surface in ('mobius','klein'):
            np.testing.assert_array_equal(lift(surface,a,b,32),[[1,0],[-1,0]])
        np.testing.assert_array_equal(lift('torus',a,b,32),[[1,-7],[-1,7]])

    def test_singular_interval_is_not_separated(self):
        m = np.array([[1.,0.,0.,1.],[1.,0.,0.,0.],[1.,0.,0.,-1.]])
        np.testing.assert_array_equal(regular(m-.1,m+.1),[True,False,True])

    def test_multiple_boundary_components(self):
        graph = csr_matrix(np.eye(9,k=1)+np.eye(9,k=-1))
        region = np.ones(9,dtype=bool)
        self.assertEqual(split_count(np.arange(9),graph,region,3),1)
        region[4] = False
        self.assertEqual(split_count(np.arange(9),graph,region,3),2)


class GraphTests(unittest.TestCase):
    def test_line_cover(self):
        x = np.arange(61, dtype=float)[:, None]
        _, logits, support, z, valid = prior(x, d=1, k=2, nn=2, seed=1)
        np.testing.assert_array_equal(logits.max(1), 0.)
        np.testing.assert_array_equal(support.max(1), 1.)
        self.assertTrue(np.any((support > 0).all(1)))
        np.testing.assert_array_equal(valid, support > 0)
        for k in range(2):
            ids = valid[:, k].astype(bool)
            # 直线的图距离等于真实距离，标准化后 MDS 坐标只差方向。
            s = x[ids, 0]
            expected = (s - s.mean()) / s.std()
            actual = z[ids, k, 0]
            np.testing.assert_allclose(actual, np.sign(actual[-1]) * expected, atol=1e-12)

    def test_insufficient_charts(self):
        x = np.array([0., 1., 10., 11., 20., 21.])[:, None]
        with self.assertRaisesRegex(ValueError, 'connected components'):
            prior(x, d=1, k=2, nn=1, seed=1)


class MeshTests(unittest.TestCase):
    def test_arc_fold_and_cycle(self):
        edges = np.array([[0, 1], [1, 2]])
        logits = np.zeros((3, 1))
        z = np.arange(3.)[:, None]
        self.assertTrue(check(edges, logits, z, 0, 0)['pl_pass'])
        folded = check(edges, logits, z[[0, 2, 1]], 0, 0)
        self.assertEqual((folded['disk'], folded['folds'], folded['pl_pass']), (1, 1, 0))
        self.assertFalse(check(np.vstack([edges, [2, 0]]), logits, z, 0, 0)['disk'])

    def test_chart_entirely_inside_one_face(self):
        # 专家 0 仅在三个重心坐标均 ≥ 1/4 时胜出，不能按顶点标签丢弃整张面。
        tri = np.array([[0, 1, 2]])
        logits = np.c_[np.zeros(3), .25 - np.eye(3)]
        z = np.array([[0., 0.], [1., 0.], [0., 1.]])
        row = check(tri, logits, z, 0, 0)
        self.assertEqual((row['cuts'], row['pieces'], row['pl_pass']), (3, 1, 1))

    def test_shared_edge_cut(self):
        # 两个三角形共用的对角线有两个交点，裁剪后必须分别对齐。
        faces = np.array([[0, 1, 2], [2, 0, 3]])
        z = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
        x = z[:, 0]
        logits = np.c_[np.zeros(4), .25 - x, x - .75]
        row = check(faces, logits, z, 0, 0)
        self.assertEqual((row['cuts'], row['pieces'], row['pl_pass']), (6, 4, 1))

    def test_surface_double_cover(self):
        # 八个同向三角形绕中心两圈，局部无反折，非相邻边仍然重合。
        rim = np.arange(1, 9)
        faces = np.c_[np.zeros(8, dtype=int), rim, np.roll(rim, -1)]
        ring = [[1., 0.], [0., 1.], [-1., 0.], [0., -1.]]
        z = np.array([[0., 0.]] + ring * 2)
        row = check(faces, np.zeros((9, 1)), z, 0, .5)
        self.assertEqual((row['disk'], row['folds'], row['pl_pass']), (1, 0, 0))
        self.assertGreater(row['contacts'], 0)


class ModelTests(unittest.TestCase):
    def test_sparse_boundary_across_scales(self):
        x = np.ones((40,3))
        for large,expected in [([2,3,4],5),([1,2,5],15)]:
            outputs = [(np.array([2,3,4]),None),(np.array(large),None)]
            with patch.object(holdout,'boundary_samples',side_effect=outputs):
                self.assertEqual(holdout.neighborhood(x,d=2,k=5)[0],expected)

    def test_fixed_edges_attribution(self):
        # Each of five edges fails at a different criterion, or passes all.
        mask = torch.tensor([[0,0,0],[1,1,1],[1,0,0],[0,1,0],[1,0,0],
                             [1,1,0],[1,0,1],[1,0,1],[1,1,0],[1,1,0]])
        logits = torch.tensor([[1.,0.,-1.],[0.,1.,-1.]]*5)
        a = torch.arange(0,10,2)
        row = counts((1-mask).float(),logits,(a,a+1))
        keys = ('switches','each','one_common','two_common','actual_pair')
        self.assertEqual(tuple(row[k] for k in keys),(5,4,3,2,1))

    def test_latent_descent(self):
        x = torch.tensor([[1.,2.],[-3.,4.]])
        z = torch.zeros((2,3,1))
        before,after = invert(lambda t: torch.cat([t,0*t],-1),z,x,20)
        self.assertTrue((after<=before).all())
        torch.testing.assert_close(after[:,0],x[:,1].abs()/np.sqrt(2.),rtol=.001,atol=.001)

    def test_vectorized_experts(self):
        moe = MoE_AE(bottleneck_dim=5, intrinsic_dim=2, n_experts=3).double()
        h = torch.randn(7, 5, dtype=torch.double, requires_grad=True)
        actual = experts(moe, h)
        expected = tuple(torch.stack(parts, 1) for parts in zip(*(m(h) for m in moe.experts)))
        torch.testing.assert_close(actual, expected)
        params = (h, *moe.experts.parameters())

        def grads(outputs):
            return torch.autograd.grad(sum(y.square().sum() for y in outputs), params)
        torch.testing.assert_close(grads(actual), grads(expected))

    def test_empirical_posterior(self):
        pool = torch.tensor([[0., 0.], [2., -1.], [-1., 3.]], dtype=torch.double)
        t = pool.new_tensor([[0.], [.3], [.7], [.9]])
        x = pool.new_tensor([[1., 2.], [.2, .3], [.5, -.6], [0., 0.]])
        residual = (x[:, None] - t[:, None] * pool) / (1 - t[:, None])
        weights = (-.5 * residual.square().sum(-1)).softmax(1)
        torch.testing.assert_close(posterior(x, t, pool, pool.square().sum(1)), weights @ pool)

    def test_adapter_preserves_clean_features(self):
        model = MoE_BottleneckNet(64)
        x = torch.randn(4, 64)
        t = torch.full((len(x), 1), .99)
        clean = model.autoencoder.encode(x, t)
        noisy = model.autoencoder.encode(x, t / 2)
        adapter = NoiseEncoder(64)
        with torch.no_grad():
            adapter.net[-1].bias.fill_(1.)
        attach(model, adapter.state_dict(), 'cpu')
        self.assertTrue(torch.equal(model.autoencoder.encode(x, t), clean))
        self.assertFalse(torch.equal(model.autoencoder.encode(x, t / 2), noisy))
