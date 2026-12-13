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
    import certify
    import inverse
    import sphere_bound
    import pair_bound
    from tangent_fit import frames
    from analytic import SmoothPlus
    from admission import audit
    from bridges import midpoints
    from partition import weights, FeatureMix, Partition
    from sparse import power
    from agreement import fit as fit_agreement
    from risk_fit import fit as fit_risk, conflicts
    from reroute import compatible, exclude_invalid
    from fixed_switches import compare as compare_switches
    from metric_floor import bound as scalar_bound
    from graph_limit import limits as graph_limits
    from joint import closed_graph, targets as joint_targets
    from joint_eval import evaluate as evaluate_joint
    from cycle_gate import CleanGate
    from local_split import search
    from report import label_mixtures
    from soft_transfer import inspect as inspect_soft
    from pde.evaluate import sample
    from pair_bound import lift, regular
    from edge_cover import split_count
    from scipy.sparse import csr_matrix


class ContinuousChecks(unittest.TestCase):
    def test_power_support_and_slope(self):
        x = torch.tensor([[0.,-.125,-.23,-.5],[0.,0.,0.,-.6],[100.,.1,0.,.2]],
                         dtype=torch.double,requires_grad=True)
        w = power(x)
        torch.testing.assert_close(w.sum(1),torch.ones(3,dtype=x.dtype))
        self.assertTrue((w[x.amax(1,keepdim=True)-x>=.5]==0).all())
        self.assertTrue(torch.autograd.gradcheck(power,(x,)))
        jac = torch.func.vmap(torch.func.jacfwd(power))(x)
        torch.testing.assert_close(jac,jac.mT)
        self.assertLessEqual(float(torch.linalg.svdvals(jac).max()),2.2)
        self.assertEqual(float(power(x[:1,:1]).detach()),1.)

    def test_partition_of_unity(self):
        logits = torch.tensor([[0.,0.,-.5],[-.2,0.,-.1],[20.,-10.,0.]],
                              dtype=torch.double,requires_grad=True)
        w = weights(logits)
        torch.testing.assert_close(w.sum(1),torch.ones(3,dtype=w.dtype))
        self.assertTrue((w>=0).all())
        self.assertTrue((w[logits.amax(1,keepdim=True)-logits>=.5]==0).all())
        torch.testing.assert_close(w,weights(logits+100))
        jac = torch.autograd.grad(w[0,2],logits)[0]
        torch.testing.assert_close(jac,torch.zeros_like(logits))

    def test_quadratic_midpoints(self):
        t = torch.linspace(-.25,.25,9,dtype=torch.double)
        x = torch.stack((t,t*t),1)
        ids = torch.arange(len(x)).expand(len(x),-1)
        middle = midpoints(x,ids,d=1)
        torch.testing.assert_close(middle[4],torch.stack((t*.5,t*t*.25),1))

    def test_no_linear_softplus_cutoff(self):
        for beta in [6.,18.]:
            act = SmoothPlus(beta)
            a = torch.tensor(20./beta,dtype=torch.double)
            b = act(a)
            self.assertGreater(float(b),float(a))
            self.assertGreater(float(act(b)),float(b))

    def test_reject_fold_even_with_small_mean_error(self):
        class Fold(torch.nn.Module):
            def forward(self,h):
                return h.abs(),h.abs()
        net = MoE_BottleneckNet(1,intrinsic_dim=1,n_experts=1).double()
        net.autoencoder.encode = lambda x,t:x/t
        net.autoencoder.decode = lambda y:y
        net.moe.experts = torch.nn.ModuleList([Fold()])
        net.moe.gate = torch.nn.Identity()
        x = torch.tensor([[-.001],[.001],[.2],[1.]],dtype=torch.double)
        record, = audit(net,x,1)
        self.assertLess(record['max_error'],.05)
        self.assertGreaterEqual(record['max_secant'],1.)
        self.assertFalse(record['accepted'])

    def test_sphere_cube_seam(self):
        def linear(m):
            w = np.c_[np.eye(3), -np.eye(3)]
            return [(w, np.zeros(6), torch.nn.Softplus(beta=1.)),
                    (w.T @ m, np.zeros(m.shape[1]))]

        gate = linear(np.c_[np.eye(3), -np.eye(3)])
        charts = [linear(np.delete(np.eye(3), i % 3, axis=1)) for i in range(6)]

        def undecided():
            with patch.object(sphere_bound, 'layers', return_value=([], gate, charts)):
                return sphere_bound.run(None, n=16, margin=.1, depth=2)[-1]['undecided']

        self.assertEqual(undecided(), 0)
        # Either side of the x=y seam now maps to the same coordinates.
        charts[0] = linear(np.array([[2**-.5,0.], [2**-.5,0.], [0.,1.]]))
        self.assertGreater(undecided(), 0)

    def test_invalid_thresholds_cannot_pass(self):
        for m in (-1.,np.nan,np.inf):
            with self.assertRaises(ValueError):
                inverse.run(None,'circle',64,1,1024,m,.05,16)
            with self.assertRaises(ValueError):
                inverse.run(None,'circle',64,1,1024,.5,m,16)
            with self.assertRaises(ValueError):
                certify.run('circle','missing',m,2,128,32,.05)
            with self.assertRaises(ValueError):
                list(domain.run(None,'sphere',32,1,m,12000))
            with self.assertRaises(ValueError):
                sphere_bound.run(None,margin=m)
            with self.assertRaises(ValueError):
                pair_bound.run(None,'klein',margin=m)

    def test_direction_on_a_line(self):
        x = torch.arange(100,dtype=torch.double)[:,None]*torch.tensor([[1.,-2.,2.]])
        axes,local,quality,radius = frames(x,1,10)
        v = (local[:,0]@axes.T)
        torch.testing.assert_close((v*x[1]).sum(1).abs(),torch.full_like(quality,3.))
        self.assertTrue((radius>0).all())
        torch.testing.assert_close(quality,torch.ones_like(quality))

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
    def test_risk_keeps_domains_fixed(self):
        from argparse import Namespace
        net = MoE_BottleneckNet(64)
        x = torch.randn(48,64)
        snapshot = {k:v.clone() for k,v in net.state_dict().items()}
        fit_risk(net,x,.6,Namespace(seed=2,batch=40,steps=6,strength=1))
        changed = [k for k,v in net.state_dict().items() if not torch.equal(snapshot[k],v)]
        self.assertTrue(any(k.startswith('moe.experts.') for k in changed))
        self.assertTrue(any(k.startswith('autoencoder.decoder.') for k in changed))
        self.assertTrue(all(k.startswith(('moe.experts.','autoencoder.decoder.')) for k in changed))

    def test_replay_detects_a_fold_with_small_pointwise_error(self):
        from types import SimpleNamespace
        x = torch.tensor([[0.],[.01],[.5],[1.]])
        support = torch.ones(4,1,dtype=torch.bool)
        model = SimpleNamespace(autoencoder=SimpleNamespace(decode=lambda y:y),
                                moe=SimpleNamespace(experts=[lambda h:(h,h)]))
        args = (support,torch.tensor(1.),4)
        self.assertEqual(len(conflicts(model,x,x,*args)),0)
        h = x.clone()
        h[:2] = h[:2].flip(0)
        actual = conflicts(model,x,h,*args)
        self.assertEqual(set(map(tuple,actual.tolist())),{(0,1,0),(1,0,0)})
        support[0] = False
        self.assertEqual(len(conflicts(model,x,h,*args)),0)

    def test_scalar_bound_deduplicates_and_preserves_short_distances(self):
        x = np.array([0.,0.,1.,2.,5.])*1.e-12
        result = scalar_bound(np.abs(x[:,None]-x))
        self.assertEqual(result['distinct'],4)
        self.assertAlmostEqual(result['lower'],.2)

    def test_training_graph_includes_reverse_edges_and_self(self):
        x = torch.tensor([[0.],[1.],[4.]])
        self.assertEqual(closed_graph(x,0).tolist(),[[0],[1],[2]])
        nodes = closed_graph(x,1)
        self.assertEqual([set(r.tolist()) for r in nodes],[{0,1},{0,1,2},{1,2}])
        prior = torch.tensor([[1.,0.]]).expand(3,-1)
        errors = torch.tensor([[.01,.20],[.02,.02],[.30,.02]])
        q,j,bad = joint_targets(errors,prior,nodes)
        # No common expert at node 1. Only expert 1 has worst error below .30.
        self.assertEqual(q.tolist(),[[1.,0.],[0.,1.],[0.,1.]])
        self.assertEqual(j[1].tolist(),[2,0])
        self.assertEqual(bad.tolist(),[False,True,True])
        q,_,_ = joint_targets(errors,prior,closed_graph(x,0))
        torch.testing.assert_close(q[1],prior[1].softmax(0))

    def test_reencoded_gate_matches_independent_predictions(self):
        torch.manual_seed(7)
        net = MoE_BottleneckNet(5,intrinsic_dim=2,n_experts=3).double()
        h = torch.randn(7,64,dtype=torch.double)
        radius = h.new_tensor(5.)
        prior = net.moe.gate(h)
        t = h.new_full((len(h),1),.99)
        costs = []
        for branch in net.moe.experts:
            y = net.autoencoder.decode(branch(h)[0])
            delta = net.autoencoder.encode(t*y,t)-h
            costs.append(delta.square().sum(1)/(radius*.0125)**2)
        penalty = torch.stack(costs,1)
        for mode,bias in [('bounded',(prior.softmax(1)+.05/3).log()),('prior',prior),('nearest',0.)]:
            gate = CleanGate(net,radius,mode)
            torch.testing.assert_close(gate(h),bias-penalty)
        scores = CleanGate(net,radius,'bounded')(h)
        for m in (0.,.5):
            active = scores>=scores.amax(1,keepdim=True)-m
            excess = penalty-penalty.amin(1,keepdim=True)
            self.assertLessEqual(float(excess[active].detach().max()),np.log(1+3/.05)+m)
        torch.testing.assert_close(net.moe.gate(h),prior)

    def test_joint_counts_use_each_models_own_outputs(self):
        from copy import deepcopy
        x = torch.zeros(2,5,4)
        x[:,:,0] = torch.linspace(0.,.02,5)
        net = MoE_BottleneckNet(4,intrinsic_dim=1,n_experts=2)
        with torch.no_grad():
            net.autoencoder.decoder[-1].weight.zero_()
            net.autoencoder.decoder[-1].bias.zero_()
            moved = deepcopy(net)
            moved.autoencoder.decoder[-1].bias.fill_(.2)
        a,b = evaluate_joint('example',dict(old=net,new=moved),x,1.,x.flatten(0,1),1)
        self.assertEqual((a['edges'],a['owner_bad'],a['damaged']),(8,0,0))
        self.assertEqual((b['edges'],b['owner_bad'],b['damaged']),(8,10,10))
        self.assertEqual(b['actual_bad'],b['neighborhood_bad'])
        self.assertAlmostEqual(b['hard'],b['soft'],places=6)

    def test_graph_floor_matches_exhaustive_assignments(self):
        from itertools import product
        error = torch.tensor([[.02,.3],[.01,.02],[.2,.03],[.01,.02]])
        a,b = torch.tensor([[0,1,2],[1,2,3]])
        r = graph_limits(error,error.argmin(1),(a,b))
        self.assertEqual((r['no_expert'],r['no_common']),(0,1))
        values = []
        for labels in product(range(2),repeat=len(error)):
            k = torch.tensor(labels)
            values.append(max(float(error[i,k[j]].max()) for i in (a,b) for j in (a,b)))
        self.assertEqual(r['graph_floor'],min(values))
        error[0,0] = float('nan')
        with self.assertRaises(ValueError):
            graph_limits(error,torch.zeros(4,dtype=torch.long),(a,b))

    def test_connected_targets_reject_conflicts_and_islands(self):
        x = np.arange(100)[:,None]/100
        e = np.zeros((len(x),1,1))
        e[10],e[11] = .02,-.02
        e[70:90] = .1
        mask = compatible(x,e,np.zeros(len(x),int),nn=4).ravel()
        # Removing the conflicting pair also disconnects the first ten points.
        np.testing.assert_array_equal(np.flatnonzero(mask),np.arange(12,70))

    def test_keep_old_and_new_switches_separate(self):
        x = torch.tensor([[[0.,.2],[0.,.2],[0.,0.]],[[0.,0.],[0.,0.],[0.,0.]]])
        a = torch.nn.functional.one_hot(torch.tensor([[0,1,1],[0,0,0]]),2)
        b = torch.nn.functional.one_hot(torch.tensor([[0,0,1],[0,0,0]]),2)
        result = compare_switches(x,a,b)
        self.assertEqual((result['fixed'],result['removed_ok'],result['added']),(1,1,1))
        self.assertEqual((result['both'],result['rescued'],result['damaged']),(0,1,0))

    def test_support_includes_runners_up(self):
        scores = torch.tensor([[1.,.9],[1.,.5],[1.,.9],[1.,.9]],requires_grad=True)
        ok = torch.tensor([[True,False],[True,False],[True,True],[False,False]])
        loss = exclude_invalid(scores,ok)
        self.assertAlmostEqual(loss.item(),.1)
        loss.backward()
        torch.testing.assert_close(scores.grad[0],torch.tensor([-.25,.25]))
        torch.testing.assert_close(scores.grad[1:],torch.zeros(3,2))

    def test_equal_count_cover_and_selected_centers(self):
        t = np.linspace(0,2*np.pi,96,endpoint=False)
        x = np.c_[np.cos(t),np.sin(t)]
        local,control,history = search(x,1,3,nn=6)
        self.assertEqual(len(local),len(control))
        self.assertEqual(history[-2]['passed'],1)
        _,target,_,_,valid = prior(x,1,len(local),6,3,anchors=local)
        np.testing.assert_array_equal(target[local].argmax(1),np.arange(len(local)))
        self.assertTrue(valid[local].diagonal().all())
        with self.assertRaises(ValueError):
            prior(x,1,2,6,3,anchors=[0,0])

    @staticmethod
    def nonlinear_model():
        class Signed(torch.nn.Module):
            def __init__(self,sign):
                super().__init__()
                self.sign = sign

            def forward(self,h):
                return self.sign*h,h

        net = MoE_BottleneckNet(2,bottleneck_dim=2,n_experts=2)
        net.autoencoder.encode = lambda x,t:x/t.clamp_min(.5)
        net.autoencoder.decode = torch.relu
        net.moe.gate = torch.nn.Identity()
        net.moe.experts = torch.nn.ModuleList([Signed(1),Signed(-1)])
        return net

    def test_soft_error_decomposition(self):
        # 两个专家等权，分别输出 0 和 1。先混合特征再解码会错误地输出 0。
        x = torch.tensor([[1.,1.],[-1.,-1.]],dtype=torch.double)
        r = inspect_soft(self.nonlinear_model(),x,channels=0,scale=2.)
        self.assertEqual(r['max_delta'],0.)
        self.assertAlmostEqual(r['soft_rmse']**2,5.)
        self.assertAlmostEqual(r['disagreement']**2,1.)
        self.assertAlmostEqual(r['expert_rmse']**2,r['soft_rmse']**2+r['disagreement']**2)

    def test_soft_sample_trajectory(self):
        x = torch.tensor([[.2,-.3],[-.15,.25]])
        final,frames = sample(self.nonlinear_model(),x.clone(),split_time=.5,hard=False)
        times = torch.linspace(.01,.99,100)
        dt = times[1]-times[0]
        path = []
        for t in times:
            h = x/t.clamp_min(.5)
            y = h.relu()
            if t>=.5:
                a,b = h.softmax(1).split(1,1)
                y = a*y+b*(-h).relu()
            x = x+(y-x)*(dt/(1-t))
            path.append(x[0])
        torch.testing.assert_close(final,x)
        torch.testing.assert_close(frames,torch.stack(path[::4]+path[-1:]))

    def test_mixtures(self):
        net = MoE_BottleneckNet(64)
        x = torch.randn(8,64)
        t = x.new_full((8,1),.99)
        h = net.autoencoder.encode(x,t)
        f,g = net.moe.expert_outputs(h)
        with self.assertRaisesRegex(ValueError,'requires a decoder'):
            net.moe(h)
        y = net.autoencoder.decode(f.flatten(0,1)).unflatten(0,g.shape)
        expected = net.autoencoder.decode((f*g[...,None]).sum(1))
        torch.testing.assert_close(FeatureMix(net)(x,t)[0],expected)
        torch.testing.assert_close(net(x,t)[0],(y*g[...,None]).sum(1))
        w = weights(net.moe.gate(h))
        torch.testing.assert_close(Partition(net)(x,t)[0],(y*w[...,None]).sum(1))
        r = dict(mode='soft',soft_w1=2.,soft=3.,hard=4.)
        self.assertEqual(next(label_mixtures([r],True)),dict(mode='feature',feature_w1=2.,feature=3.,hard=4.))
        self.assertEqual(next(label_mixtures([r],False)),r)

    def test_agreement_keeps_routing_fixed(self):
        from argparse import Namespace
        net = MoE_BottleneckNet(64)
        x = torch.randn(48,64)
        snapshot = {k:v.clone() for k,v in net.state_dict().items()}
        fit_agreement(net,x,.6,Namespace(seed=2,batch=8,steps=6,strength=3.))
        changed = [k for k,v in net.state_dict().items() if not torch.equal(snapshot[k],v)]
        self.assertTrue(changed)
        self.assertTrue(all(k.startswith('moe.experts.') for k in changed))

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
        base = model.autoencoder
        attach(model, adapter.state_dict(), 'cpu')
        self.assertIs(certify.clean_base(model),base)
        self.assertTrue(torch.equal(model.autoencoder.encode(x, t), clean))
        self.assertFalse(torch.equal(model.autoencoder.encode(x, t / 2), noisy))
