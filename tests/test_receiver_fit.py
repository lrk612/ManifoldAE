"""Check receiver selection, per-chart regression, and frozen coordinates."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import receiver_fit as fit
    import test_curvature_step as curves
    from step_eval import explicit


class ReceiverFitTests(unittest.TestCase):
    def test_proposals_deduplicate_triples_and_exclude_source(self):
        k = torch.tensor([0,0,0,2])
        ids = torch.tensor([[1,9],[9,12],[9,18],[9,22]])
        s = torch.tensor([1.,.4,.2]).repeat(4,2,6,1)
        e = torch.tensor([0.,.03,.01]).repeat(4,2,6,1)
        # Same edge chosen from opposite sides. The stable winner is expert 1.
        e[0,0,4,1:] = .2
        e[1,1,3,1:] = .2
        # Keep two distinct assignments at the same left frame.
        s[2,0,:,2] = .6
        s[3,:,:,2] = 1.2
        e[3,:,:,2] = 0.
        e[3,1,:,0:2] = .2
        src,dst,left = fit.propose((k,None,s,e,ids,None))
        self.assertTrue((src!=dst).all())
        self.assertEqual(sorted(zip(src.tolist(),dst.tolist(),left.tolist())),
                         [(0,1,9),(0,2,9),(2,0,9)])

    def test_primary_anchors_against_augmented_least_squares(self):
        g = torch.Generator().manual_seed(53)
        z = torch.randn(32,2,generator=g,dtype=torch.double)
        y = torch.randn(32,5,generator=g,dtype=torch.double)
        primary = z[::2]
        layer = fit.regression(z,y,primary,max_centers=3)
        self.assertEqual(layer.W.shape,(2,2))
        self.assertEqual(layer.c.shape,(3,2))
        def kernel(v):
            delta = ((v-layer.mean)@layer.W)[:,None]-layer.c
            return torch.exp(-.5*delta.square().sum(2)/layer.r.square())
        X,A = kernel(z),kernel(primary)
        ridge = .1**.5*torch.eye(len(layer.c),dtype=z.dtype)
        def solve(weight):
            design = torch.cat((X,weight*A,ridge))
            target = torch.cat((y,y.new_zeros(len(A)+len(ridge),y.size(1))))
            return torch.linalg.lstsq(design,target).solution
        expected = solve(2.)
        torch.testing.assert_close(layer(z),X@expected)
        self.assertLess(layer(primary).norm(),(A@solve(0.)).norm())

    def test_single_and_coincident_target_sites(self):
        primary = torch.tensor([[-1.,0.],[1.,0.],[0.,1.],[0.,-1.]],dtype=torch.double)
        for n in (1,3):
            z = primary.new_full((n,2),.75)
            y = primary.new_ones((n,4))
            layer = fit.regression(z,y,primary)
            self.assertEqual(layer.c.shape,(1,2))
            self.assertTrue(torch.isfinite(layer.coef).all())
            self.assertTrue(((layer(z)>0)&(layer(z)<1)).all())
            torch.testing.assert_close(layer(z),layer.coef.expand(n,-1))

    def test_empty_layer_and_missing_primary_support(self):
        z = torch.arange(6,dtype=torch.double).reshape(3,2)
        y = z.new_empty(0,5)
        layer = fit.regression(z[:0],y,z)
        self.assertIsInstance(layer,fit.Extension)
        torch.testing.assert_close(layer(z),z.new_zeros(len(z),5))
        torch.testing.assert_close(layer(z[:0]),y)
        with self.assertRaises(ValueError):
            fit.regression(z[:0],y,z[:2])

    @torch.no_grad()
    def test_restore_keeps_old_decoder_inside_encoder(self):
        case = curves.CurvatureTests()
        case.setUp()
        ref,x = case.ref,case.x
        layers,_ = fit.learn(ref,x,[x[:12],x[:0]],1.)
        state = dict(signature=fit.signature(ref,x),
                     layers=dict(target=[q.state_dict() for q in layers]))
        with tempfile.TemporaryDirectory() as tmp,patch.object(fit,'OUT',Path(tmp)):
            torch.save(state,Path(tmp)/'decoder.pth')
            new = fit.load_receivers(ref,x,'.')['target']
            with self.assertRaises(ValueError):
                fit.load_receivers(ref,x.flip(0),'.')
            with patch.object(ref.moe.experts[0].encoder,'strength',.125):
                with self.assertRaises(ValueError):
                    fit.load_receivers(ref,x,'.')
        h = fit.encode(ref,x)
        torch.testing.assert_close(fit.encode(new,x),h)
        for a,b,layer in zip(ref.moe.experts,new.moe.experts,layers):
            self.assertIs(b.encoder.branch,b.decoder.decoder)
            f,z = a(h)
            corrected,code = b(h)
            self.assertEqual(code.shape,(len(x),2))
            torch.testing.assert_close(code,z,rtol=0.,atol=0.)
            torch.testing.assert_close(new.autoencoder.decode(corrected),
                                       ref.autoencoder.decode(f)+layer(z))
        self.assertGreater(layers[0](ref.moe.experts[0].encoder(h)).norm(),0.)
        explicit(new,x,.65)


if __name__=='__main__':
    unittest.main()
