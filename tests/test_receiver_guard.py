"""Independent tests for constrained z-only updates of receiving charts."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import receiver_guard as guard
    from receiver_fit import regression


def edges(x,z):
    links = set()
    for data in (x,z):
        for i,q in enumerate(data):
            dist = (data-q).norm(dim=1)
            dist[i] = torch.inf
            for j in dist.argsort()[:min(24,len(data)-1)].tolist():
                links.add(tuple(sorted((i,j))))
    return torch.tensor(sorted(links)).T


class ReceiverGuardTests(unittest.TestCase):
    def test_graph_across_blocks(self):
        gen = torch.Generator().manual_seed(37)
        x,z = [torch.randn(273,d,generator=gen,dtype=torch.double) for d in (4,2)]
        i,j = guard.neighbors(x,z)
        self.assertTrue(((i<256)&(j>=256)).any())
        self.assertTrue((i<j).all())
        torch.testing.assert_close(torch.stack([i,j]),edges(x,z))

    def test_row_projection(self):
        # Only the first row acts on the ball. The orthogonal component is free.
        p = torch.tensor([[1.,2.],[3.,4.]],dtype=torch.double)
        B = p.new_tensor([[2.,0.]])
        r = p.new_tensor([[1.,0.]])
        new = guard.project(p,B,r,p.new_tensor([2.5]))
        torch.testing.assert_close(new,p.new_tensor([[.25,1.],[3.,4.]]),atol=1.e-7,rtol=1.e-7)

    def test_protection_and_actual_counts(self):
        gen = torch.Generator().manual_seed(89)
        x = torch.randn(83,6,generator=gen,dtype=torch.double)*.02
        x[-1] = x[0]
        r = torch.randn(x.shape,generator=gen,dtype=x.dtype)*.009
        primary = x[:,:3]
        z = .8*primary
        target = torch.randn(x.shape,generator=gen,dtype=x.dtype)*.5
        layer = regression(z,target,primary)
        original = layer.coef.clone()
        i,j = edges(x,(primary-layer.mean)@layer.W)
        length = (x[i]-x[j]).norm(dim=1)
        use = length>1.e-12
        i,j = i[use],j[use]
        def score(res):
            return res.norm(dim=1)*2.<=.05,(res[i]-res[j]).norm(dim=1)<length[use]
        points,pairs = score(r)
        raw,links = score(r+layer(primary))
        self.assertTrue((~points).any() and (~pairs).any())
        self.assertTrue((points&~raw).any() and (pairs&~links).any())
        guarded,s = guard.protect(layer,z,primary,x,r,2.)
        torch.testing.assert_close(layer.coef,original)
        self.assertNotEqual(guarded.coef.data_ptr(),layer.coef.data_ptr())
        self.assertGreater(float(guarded.coef.norm()),0.)
        self.assertEqual((s['n'],s['edges']),(len(x),len(i)))
        self.assertEqual((s['valid'],s['valid_edges']),(int(points.sum()),int(pairs.sum())))
        self.assertEqual(s['raw_lost'],int((points&~raw).sum()))
        self.assertEqual(s['raw_added'],int((pairs&~links).sum()))
        passed,valid = score(r+guarded(primary))
        self.assertFalse((points&~passed).any() or (pairs&~valid).any())
        self.assertEqual((s['lost'],s['added']),(0,0))
        # Deliberately defeat the active-set solver. The last step must still protect.
        with patch.object(guard,'project',side_effect=lambda p,*args:p):
            scaled,s = guard.protect(layer,z,primary,x,r,2.)
        self.assertTrue(0.<s['alpha']<1.)
        torch.testing.assert_close(scaled.coef,original*s['alpha'])
        passed,valid = score(r+scaled(primary))
        self.assertFalse((points&~passed).any() or (pairs&~valid).any())

    def test_empty_extension(self):
        p = torch.arange(10,dtype=torch.double)[:,None]
        layer = regression(p[:0],p[:0],p)
        safe,s = guard.protect(layer,p[:0],p,p,p*0,1.)
        self.assertEqual((s['edges'],s['valid_edges'],s['alpha'],s['active']),(45,45,1.,0))
        torch.testing.assert_close(safe(p),p*0)


if __name__=='__main__':
    unittest.main()
