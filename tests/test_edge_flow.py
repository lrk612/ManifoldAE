"""Independent checks of velocity and reconstruction fits on temporal edges."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import edge_flow as flow
    import test_curvature_step as curves


class EdgeFlowTests(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(520)
        self.sample = lambda *shape:torch.randn(*shape,generator=g,dtype=torch.double)

    def test_velocity_system_including_chunk_boundary(self):
        F,v = self.sample(50,4),self.sample(50,3)
        i,j = torch.where(~torch.eye(len(v),dtype=torch.bool))
        pairs = torch.stack([i,j],1)
        # A directed incidence matrix gives the full unchunked quadratic.
        eye = torch.eye(len(v),dtype=v.dtype)
        D = (eye[i]-eye[j])/len(pairs)**.5
        G,b = flow.velocity_system(F,v,pairs)
        torch.testing.assert_close(G,(D@F).T@(D@F))
        torch.testing.assert_close(b,-(D@F).T@(D@v))
        self.assertAlmostEqual(flow.speed(v,pairs),float((D@v).norm()))

    def test_inverse_system_matches_explicit_feature_major_design(self):
        A,T,r = self.sample(11,4),self.sample(11,6,3),self.sample(11,6)
        H,b = flow.inverse_system(A,T,r)
        X = torch.cat([torch.kron(a[None],t) for a,t in zip(A,T)])
        torch.testing.assert_close(H,(X.T@X)/len(A))
        torch.testing.assert_close(b.flatten(),-(X.T@r.flatten())/len(A))

    def test_joint_and_single_objectives_against_least_squares(self):
        A,T,r = self.sample(8,4),self.sample(8,5,2),self.sample(8,5)
        prior,F,v = self.sample(7,4),self.sample(6,4),self.sample(6,2)
        pairs = torch.tensor([[0,2],[3,0],[5,4],[3,1],[4,1]])
        i,j = pairs.T
        H = prior.T@prior
        data = flow.inverse_system(A,T,r)
        smooth = flow.velocity_system(F,v,pairs)
        for with_data,with_speed in ((True,False),(False,True),(True,True)):
            def residual(C):
                terms = [(prior@C).flatten()]
                if with_data:
                    error = r+(T@(A@C)[:,:,None]).squeeze(2)
                    terms.append(error.flatten()/len(A)**.5)
                if with_speed:
                    new = v+F@C
                    terms.append((new[i]-new[j]).flatten()/len(i)**.5)
                return torch.cat(terms)
            zero = A.new_zeros(4,2)
            design = torch.autograd.functional.jacobian(residual,zero).flatten(1)
            expected = torch.linalg.lstsq(design,-residual(zero)).solution
            actual = flow.solve(H,data if with_data else (0.,0.),
                                smooth if with_speed else (0.,0.),2)
            torch.testing.assert_close(actual.flatten(),expected,atol=1.e-11,rtol=1.e-11)

    def test_neighbors_exclude_shared_vertices_and_keep_separate_runs(self):
        ids = torch.arange(517)
        ids[512:] += 2
        mid = self.sample(len(ids),3)
        mid[512] = mid[511]  # Different runs, distinct endpoints, equal midpoints.
        rows = flow.neighbors(mid,ids,3)
        expected = []
        for i,u in enumerate(mid):
            allowed = torch.where((ids-ids[i]).abs()>1)[0]
            idx = (mid[allowed]-u).square().sum(1).argsort()[:3]
            expected.extend((i,j) for j in allowed[idx].tolist())
        torch.testing.assert_close(rows,torch.tensor(expected))
        for n in (0,1,2):
            empty = flow.neighbors(mid[:n],ids[:n])
            self.assertEqual(empty.shape,(0,2))
            self.assertEqual(flow.speed(mid,empty),0.)
            for term in flow.velocity_system(mid[:n],mid[:n,:2],empty):
                torch.testing.assert_close(term,torch.zeros_like(term))

    @torch.no_grad()
    def test_both_graphs_use_only_consecutive_in_chart_frames(self):
        case = curves.CurvatureTests()
        case.setUp()
        ref,x = case.ref,case.x
        ids = torch.arange(len(x))
        ids[10:] += 1
        ids[24:] += 3
        left = torch.where(ids.diff()==1)[0]
        z = ref.moe.experts[0].encoder(flow.encode(ref,x))
        center,W = flow.normalize(x,z)
        q = (z-center)@W*.75
        with patch.object(flow,'neighbors',wraps=flow.neighbors) as graph:
            fits = list(flow.fit_chart(ref,0,x,ids,.75))
        self.assertEqual(graph.call_count,2)
        for call,points in zip(graph.call_args_list,(q,x)):
            mid,keys = call.args
            torch.testing.assert_close(keys,ids[left])
            torch.testing.assert_close(mid,.5*(points[left]+points[left+1]))
        self.assertEqual([name for name,_,_ in fits],list(flow.TAGS))
        for _,_,row in fits:
            self.assertEqual(row['edges'],len(x)-3)


if __name__=='__main__':
    unittest.main()
