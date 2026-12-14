"""Independent checks of shortcuts, subspace limits and ownership in coordinate audits."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix,diags
import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from pair_eval import adjacency
    from pair_probe import paired,projection,distance_to_train
    from pair_shortcut import prune,target
    from pair_slope import solve
    from pair_extend import aligned,outside,support


class ProbeTests(unittest.TestCase):
    def test_prune_only_long_detours(self):
        x = np.zeros((12,12))
        i = np.arange(11)
        x[i,i+1] = 1.
        x[0,11],x[0,2] = 1.5,1.8
        # Include a genuine loop at the connectivity radius.
        x[5,10] = 1.
        adj = csr_matrix(x+x.T)
        p,r,a,b = prune(adj)
        self.assertEqual(r,1.)
        self.assertEqual(list(zip(a,b)),[(0,11)])
        self.assertEqual(p[0,2],1.8)
        self.assertEqual(p[5,10],1.)
        self.assertEqual(p[11,0],0.)
        self.assertEqual(adj[11,0],1.5)
        ix = np.random.default_rng(43).permutation(12)
        q = prune(adj[ix][:,ix])[0]
        self.assertEqual((q-p[ix][:,ix]).nnz,0)

    def test_preserve_chart_connectivity(self):
        adj = diags([np.ones(7)]*2,[-1,1],format='csr')
        ref = torch.zeros(8,1,1)
        p = SimpleNamespace(weight=torch.ones(8,1),anchors=[0],ref=ref,d=1)
        self.assertTrue(target(p,adj).diff(dim=0).abs().min()>.1)
        p.weight[5] = 0.
        self.assertIsNone(target(p,adj))

    def test_nonorthogonal_basis_and_heldout_distances(self):
        x = torch.tensor([[2.,1.,4.],[1.,3.,-3.]])
        b = SimpleNamespace(axes=torch.tensor([[1.,1.],[2.,3.],[0.,0.]]),
                            mean=torch.tensor([1.,1.,0.]))
        err,bad = projection(x,b,.2)
        self.assertAlmostEqual(err,2**-.5,places=8)
        self.assertEqual(bad,2)
        train = torch.tensor([[2.,1.,2.],[1.,3.,-3.],[0.,0.,1.]])
        median,q,far = distance_to_train(x,train,.1)
        self.assertEqual((median,far),(0.,1))
        self.assertAlmostEqual(q,.19)

    def test_distinct_neighbor_in_same_chart(self):
        x = torch.tensor([[0.],[1.],[.05],[.07],[3.]])
        s = torch.eye(3)[[0,0,1,1,2]]
        z = torch.tensor([0.,0.,0.,0.,0.])[:,None,None].expand(-1,3,-1)
        result = adjacency(x,s,z,1.)
        self.assertEqual((result['neighbors'],result['far']),(4,2))

    def test_pairing_checks_router_and_transform(self):
        def model():
            m = nn.Module()
            m.moe = nn.Module()
            m.moe.gate = nn.Linear(1,1)
            m.autoencoder = nn.Module()
            m.autoencoder.register_buffer('center',torch.zeros(1))
            return m
        a,b = model(),model()
        b.load_state_dict(a.state_dict())
        paired({'a':a,'b':b})
        b.autoencoder.center[0] = 1.
        with self.assertRaises(ValueError):
            paired({'a':a,'b':b})
        b.load_state_dict(a.state_dict())
        with torch.no_grad():
            b.moe.gate.bias.add_(1.)
        with self.assertRaises(ValueError):
            paired({'a':a,'b':b})

    def test_undefined_secant_scale(self):
        for weight in (torch.zeros(3),torch.ones(3)):
            with self.assertRaises(ValueError):
                solve(torch.eye(3),torch.ones(3,1),weight,torch.tensor([[1],[2],[0]]),.01)

    def test_interval_uses_fitted_candidates_and_owner(self):
        logits = torch.tensor([[8.,0.],[0.,4.],[0.,7.]])
        z = torch.tensor([[0.,-40.],[2.,3.],[99.,2.]])
        limits = support(logits,z)
        torch.testing.assert_close(limits[0],torch.tensor([0.,2.]))
        torch.testing.assert_close(limits[1],torch.tensor([2.,3.]))
        self.assertEqual(outside(logits,z,limits),0)
        self.assertEqual(outside(logits,z+1.,limits),1)

    def test_continue_both_ends_with_shuffled_ids(self):
        x = torch.arange(1.,7.)[:,None]
        order = torch.tensor([3,2,1,4,5,0])
        weight = torch.stack((x[:,0]<=3,x[:,0]>=4),1)[order].float()
        ref = torch.cat((-x,x),1)[order,:,None]
        p = SimpleNamespace(raw=x,order=order,K=2,degree=1,weight=weight,ref=ref,
                            scores=weight,nbr=order[:,None],radius=1.,mean=x.new_zeros(1),
                            axes=torch.eye(1),axes0=torch.eye(1))
        train = torch.cat((x,torch.tensor([[0.],[7.]])))
        path = torch.tensor([6,0,1,2,3,4,5,7])
        for ids in [path,path.flip(0)]:
            a = aligned(p,train,ids)
            torch.testing.assert_close(a.ref[-2:,:,0],torch.tensor([[0.,0.],[0.,7.]]))
            torch.testing.assert_close(a.nbr[-2:,0],torch.tensor([5,4]))
            torch.testing.assert_close(a.weight[-2:],torch.eye(2))
            torch.testing.assert_close(a.weight[:-2],weight)
        self.assertEqual(len(p.ref),6)


if __name__=='__main__':
    unittest.main()
