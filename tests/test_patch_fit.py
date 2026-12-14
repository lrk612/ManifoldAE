"""CPU checks for constrained decoder updates, using two affine charts."""
import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import patch_fit as pf


def data(values):
    return torch.tensor(values,dtype=torch.double)


def model():
    net = nn.Module()
    net.autoencoder = nn.Module()
    net.autoencoder.encode = lambda x,t:x/t
    net.autoencoder.decode = nn.Identity()
    net.moe = nn.Module()
    net.moe.gate = lambda x:torch.stack((x[:,0],-x[:,0]),1)
    net.moe.experts = nn.ModuleList()
    for _ in range(2):
        e = nn.Module()
        e.encoder = lambda x:torch.stack((x[:,1],-x[:,0]),1)
        e.decoder = lambda z:torch.stack((-z[:,1]+.01,z[:,0]),1)
        net.moe.experts.append(e)
    return net


class PatchFitTests(unittest.TestCase):
    def setUp(self):
        self.net = model()
        self.run = data([[-.55,0.],[-.2,.1],[-.1,-.2],[.15,.1],[.6,.3]])[None]

    def setup_maps(self):
        x,p,ij,_,_ = pf.samples(self.net,[self.run])
        models = [r[0] for r in pf.prepare(self.net,x,p,ij,96)]
        return models,p

    def test_projected_radial_correction_and_existing_failures(self):
        A = torch.eye(4,dtype=torch.double)
        r = data([[0.,0.],[.3,.4],[0.,.6],[0.,.5]])
        delta = data([[0.,0.],[.3,.4],[1.,0.],[0.,.1]])
        B,step = pf.projected(A,r,delta,data([0.,1.,.5,.5]))
        # No motion at zero, retain one fifth of the old slack, ignore old failures.
        torch.testing.assert_close(B,A[[1,3]])
        torch.testing.assert_close(step,data([[-.06,-.08],[0.,-.1]]))
        _,empty = pf.projected(A,r,torch.zeros_like(r),1.)
        self.assertEqual(empty.shape,(0,2))

    def test_update_damped_normal_equation_and_rescaling(self):
        A = data([[1.,2.,3.],[1.,2.,3.],[0.,0.,0.]])
        b = data([[.2,.4],[.8,.3],[0.,0.]])
        u = pf.update([(A,b)])
        # Rank-deficient rows still yield the unique ridge solution.
        torch.testing.assert_close(A.T@(A@u-b)/14.+.05*u,torch.zeros_like(u))
        w = data([[1.e-4],[1.e3],[2.]])
        torch.testing.assert_close(pf.update([(A[:1]*w[:1],b[:1]*w[:1]),
                                             (A[1:]*w[1:],b[1:]*w[1:])]),u)
        self.assertIsNone(pf.update([(A[:0],b[:0])]))

    def test_metric_values_directions_and_empty_contacts(self):
        F = data([[1.,2.],[2.,4.],[0.,0.]])
        C = data([[.3,.4],[1.,0.]])
        J = [C.flip(0),C.flip(1)]
        W = data([[.1,.5],[.2,-.25]])
        for contacts,axes in [(C,J),(C,[]),(C[:0],[])]:
            L = pf.metric(F,contacts,axes)
            objective = (F@W).square().sum()/len(F)+.005*W.square().sum()
            if len(contacts):
                objective += sum((m@W).square().sum() for m in [contacts,*axes])/len(C)
            torch.testing.assert_close((L.T@W).square().sum(),objective)
            self.assertTrue((L.diag()>0.).all())

    def test_repair_recovers_pair_without_suppressing_remote_update(self):
        x = data([[0.],[.1],[5.]])
        F = torch.eye(3,dtype=torch.double)
        W = data([[-.09],[.09],[.2]])
        C = F[:0]
        L = pf.metric(F,C,[])
        w = pf.repair(None,F,x,x,C,x[:0],x[:0],None,W,L,1.)
        self.assertEqual(pf.pairs(x,x-x,F@W).tolist(),[[0,1]])
        self.assertEqual(len(pf.pairs(x,x-x,F@w)),0)
        self.assertGreater(float(w[1]-w[0]),.07)
        torch.testing.assert_close(w[2],W[2])
        torch.testing.assert_close(w[:2].sum(),W[:2].sum())

    def test_feasible_update_roundtrip_through_nondiagonal_metric(self):
        F = data([[1.,.5],[.2,1.],[.1,.2]])
        x = data([[0.,0.],[1.,1.],[2.,3.]])
        W = data([[.1,0.],[0.,.05]])
        C = F[:0]
        L = pf.metric(F,C,[])
        w = pf.repair(None,F,x,x,C,x[:0],x[:0],None,W,L,.2)
        torch.testing.assert_close(w,W)
        self.assertFalse(torch.equal(L,L.T))

    def test_repair_restores_destination_membership(self):
        # The decoded contact leaves only the second chart at the candidate step.
        x = data([[.2,0.]])
        C = data([[1.]])
        W = data([[.12,0.]])
        labels = torch.tensor([[0,1]])
        L = pf.metric(C,C,[])
        self.assertEqual(pf.membership(self.net,x+C@W).tolist(),[[True,False]])
        w = pf.repair(self.net,C,x,x,C,x,x,labels,W,L,1.)
        self.assertTrue(pf.membership(self.net,x+C@w).all())
        self.assertGreater(float(w[0,0]),0.)

    def test_site_propagates_chart_directions(self):
        models,p = self.setup_maps()
        m = models[0]
        Q = data([[.3,-.2],[0.,.4]]).expand(len(p),2,2)
        C,y,J = pf.site(self.net,0,m,p,Q)
        design = lambda x:m.design(self.net.moe.experts[0].encoder(x))
        torch.testing.assert_close(C,design(p))
        torch.testing.assert_close(y,p+data([.01,0.]))
        self.assertEqual(len(J),2)
        for v,j in zip(Q.unbind(1),J):
            numeric = (design(p+1.e-6*v)-design(p-1.e-6*v))/(2.e-6)
            torch.testing.assert_close(numeric,j,rtol=1.e-6,atol=1.e-8)
        C,y,J = pf.site(self.net,0,m,p[:0],Q[:0])
        self.assertEqual((C.shape,y.shape,J),((0,len(m.c)),(0,2),[]))

    def test_guard_distinguishes_beneficial_and_harmful_moves(self):
        models,_ = self.setup_maps()
        for m in models:
            m.coef[:,0] = -.005
        for sign in (1.,-1.):
            if sign<0:
                for m in models:
                    m.coef.neg_()
            source = [m.coef.clone() for m in models]
            with contextlib.redirect_stdout(io.StringIO()):
                maps,rows = pf.fit(self.net,[self.run],models,1.)
            self.assertEqual(len(rows),8)
            for k,m in enumerate(models):
                torch.testing.assert_close(m.coef,source[k])
                for raw,safe in [('local','limited'),('jet','protected')]:
                    torch.testing.assert_close(maps[raw][k].coef,source[k])
                    row, = [r for r in rows if r['tag']==safe and r['expert']==k]
                    self.assertLessEqual(row['after'],row['before'])
                    self.assertEqual(row['step'],1. if sign>0 else 0.)
                    torch.testing.assert_close(maps[safe][k].coef,source[k]*row['step'])

    def test_refuse_missing_chart_or_different_basis(self):
        models,_ = self.setup_maps()
        with self.assertRaisesRegex(ValueError,'Missing chart'):
            pf.fit(self.net,[self.run],models[:1],1.)
        models[0].mean.add_(1.)
        with self.assertRaisesRegex(ValueError,'kernel centers'):
            pf.fit(self.net,[self.run],models,1.)


if __name__=='__main__':
    unittest.main()
