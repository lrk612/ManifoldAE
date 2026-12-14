"""Check the inverse fit against explicit least squares on a small overlapping cover."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from domain_readout import edges,solve,split,weights


class DomainReadoutTests(unittest.TestCase):
    def test_holdout_groups_all_experts_by_sample(self):
        ids = torch.arange(25)
        hold = split(ids,25,17)
        self.assertEqual(int(hold.sum()),5)
        repeated = torch.cat((ids.flip(0),ids[::2],ids))
        self.assertTrue(torch.equal(split(repeated,25,17),hold[repeated]))

    def test_weight_plateau_decay_and_floor(self):
        gap = torch.tensor([0.,.49,.5,.51,1.5,5.9,1000.],dtype=torch.double)
        torch.testing.assert_close(weights(gap,'flat'),torch.ones_like(gap))
        for mode,rate,floor in [('taper',1.,.01),('core',4.,.0001),('secant',4.,.0001)]:
            with self.subTest(mode=mode):
                w = weights(gap,mode)
                torch.testing.assert_close(w[:3],torch.ones_like(w[:3]))
                expected = floor+(1.-floor)*torch.exp(-rate*(gap[3:]-.5))
                torch.testing.assert_close(w[3:],expected,rtol=1.e-12,atol=1.e-14)
                self.assertTrue((w[3:]<w[2:-1]).all())
                self.assertEqual(float(w[-1]),floor)
        with self.assertRaises(ValueError):
            weights(gap,'missing')

    @staticmethod
    def cover():
        # Point 1 is held out. Neighbors missing in an expert are skipped.
        t = torch.tensor([0.,.002,.01,.035,.09,.23],dtype=torch.double)
        x = torch.stack((t,t.square()),1)
        i = torch.tensor([3,0,2,5,3,4,0])
        k = torch.tensor([1,0,0,0,0,1,1])
        pairs = [(0,6),(1,2),(1,4),(2,1),(2,4),(3,4),(4,2),(4,1),(5,0),(6,0)]
        return x,i,k,pairs

    def test_edges_stay_within_expert_and_training_fold(self):
        x,i,k,pairs = self.cover()
        a,b = edges(x,i,k,count=2)
        self.assertCountEqual(zip(a.tolist(),b.tolist()),pairs)
        self.assertTrue(torch.equal(k[a],k[b]))

    def test_readout_matches_explicit_augmented_design(self):
        x,i,k,pairs = self.cover()
        gap = x.new_tensor([1.,0.,0.,0.,0.,0.,2.])
        design = torch.randn(len(i),4,dtype=x.dtype,generator=torch.Generator().manual_seed(8))
        y = x[i]
        a,b = torch.tensor(pairs).T
        for mode in ('flat','taper','core','secant'):
            with self.subTest(mode=mode):
                w = weights(gap,mode)
                lhs,rhs = [design*w.sqrt()[:,None]],[y*w.sqrt()[:,None]]
                if mode=='secant':
                    dx = y[a]-y[b]
                    scale = .05*(torch.minimum(w[a],w[b])/2/(dx.square().sum(1)+.01**2)).sqrt()
                    lhs.append((design[a]-design[b])*scale[:,None])
                    rhs.append(dx*scale[:,None])
                lhs.append(torch.eye(4,dtype=x.dtype)*1.e-7**.5)
                rhs.append(x.new_zeros(4,x.size(1)))
                expected = torch.linalg.lstsq(torch.cat(lhs),torch.cat(rhs)).solution
                actual = solve(x,i,k,gap,design,mode,neighbors=2)
                torch.testing.assert_close(actual,expected,rtol=1.e-9,atol=1.e-12)


if __name__=='__main__':
    unittest.main()
