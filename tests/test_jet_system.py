"""Compare the speed normal equations with explicit small CPU designs."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from jet_system import jet_inverse
    from edge_flow import inverse_system


class JetSystemTests(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(581)
        self.sample = lambda *shape:torch.randn(*shape,generator=g,dtype=torch.double)

    def test_full_design_and_quadratic(self):
        for n,p,D,d in ((13,5,7,3),(1,4,2,3),(1,1,1,1)):
            A,dA = self.sample(n,p),self.sample(n,p)
            T,dT = self.sample(n,D,d),self.sample(n,D,d)
            r,C = self.sample(n,D),self.sample(p,d)
            H,b = jet_inverse(A,dA,T,dT,r)
            X = torch.cat([torch.kron(a[None],dt)+torch.kron(da[None],t)
                           for a,da,t,dt in zip(A,dA,T,dT)])
            self.assertTrue(torch.equal(H,H.T))
            self.assertEqual(b.shape,C.shape)
            torch.testing.assert_close(H,(X.T@X)/n,rtol=1.e-12,atol=1.e-12)
            torch.testing.assert_close(b.flatten(),-(X.T@r.flatten())/n,rtol=1.e-12,atol=1.e-12)
            v = r+(dT@(A@C)[...,None]+T@(dA@C)[...,None]).squeeze(-1)
            c = C.flatten()
            value = r.square().sum()/n+c@H@c-2*(C*b).sum()
            torch.testing.assert_close(value,v.square().sum()/n,rtol=1.e-12,atol=1.e-12)

    def test_single_term_matches_inverse_system(self):
        A,dA = self.sample(3,8).T,self.sample(3,8).T
        T,dT = self.sample(8,2,5).transpose(1,2),self.sample(8,2,5).transpose(1,2)
        r = self.sample(8,5)
        torch.testing.assert_close(jet_inverse(A,dA,T,dT*0,r),inverse_system(dA,T,r))
        torch.testing.assert_close(jet_inverse(A,dA,T*0,dT,r),inverse_system(A,dT,r))

    def test_empty_or_cancelled_velocity(self):
        for n in (0,6):
            A,T,r = self.sample(n,3),self.sample(n,4,2),self.sample(n,4)
            H,b = jet_inverse(A,-A,T,T,r)
            torch.testing.assert_close(H,A.new_zeros(6,6))
            torch.testing.assert_close(b,A.new_zeros(3,2))

    def test_no_residual_broadcasting(self):
        A,T = self.sample(3,2),self.sample(3,4,2)
        with self.assertRaises(ValueError):
            jet_inverse(A,A,T,T,self.sample(1,4))


if __name__=='__main__':
    unittest.main()
