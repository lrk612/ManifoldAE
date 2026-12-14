"""Check disjoint time windows, Hermite separation and paired winding counts."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from arc_search import pack
    from edge_windows import chart,counts,separated,windows


def synthetic(shift):
    def gate(p):
        ok = (p[:,2]<3.5)&((p[:,2]<2.5)|(p[:,1].abs()<=2))
        return torch.stack((ok.double(),(~ok).double()),1)
    def encode(p):
        return torch.stack((p[:,0]+shift*p[:,2],p[:,1]),1)
    return SimpleNamespace(autoencoder=SimpleNamespace(encode=lambda x,t:x/t),
                           moe=SimpleNamespace(gate=gate,experts=[SimpleNamespace(encoder=encode)]))


class EdgeWindowTests(unittest.TestCase):
    def test_extension_cannot_jump_tracks_or_share_endpoints(self):
        ids = torch.tensor([0,1,2,3,4,5,6,7,8,10,11,12])
        pair = torch.tensor([[1,4],[1,5],[1,9],[7,10],[0,3],[2,11],[10,11]])
        mask,idx = windows(ids,pair,3)
        self.assertEqual(mask.tolist(),[False,True,False,True,False,False,False])
        self.assertEqual(ids[idx].tolist(),[[[0,1,2],[4,5,6]],[[6,7,8],[10,11,12]]])
        mask,idx = windows(ids,pair,1)
        self.assertEqual(mask.tolist(),[True]*6+[False])
        torch.testing.assert_close(idx[:,:,0],pair[:6])

    def test_separation_checks_all_cubic_controls(self):
        # Parallel lines only separate after removing the mean tangent.
        x = torch.zeros(3,2,1,2,dtype=torch.double)
        x[:,1,:,1] = .1
        x[2,1,:,1] = 1.e-6
        y = x+x.new_tensor([1.,0.])
        u,v = y-x,y-x
        u[1,1,0,1] = -2.  # The second curve now actually crosses the first.
        root = torch.stack((x[:,0,0],y[:,1,0]),1)
        self.assertEqual(separated((x,y,u,v),root,1.).tolist(),[True,False,False])

    def test_invalid_boundary_excluded_from_both_sides(self):
        ref = torch.tensor([[[-1.,0.],[1.,0.]],[[0.,-1.],[0.,1.]]],
                           dtype=torch.double).repeat(6,1,1,1)
        z = ref.clone()
        z[1,1,:,0] = 2.
        z[[2,5],1,:,0] = 1.
        ref[3,1,:,0] = 2.
        ref[[4,5],1,:,0] = 1.
        self.assertEqual(counts(z,ref),dict(valid=3,invalid=3,base_invalid=2,new_invalid=2,
                         before_invalid=1,before=2,after=2,stable=1,kept=1,lost=1,added=1))

    def test_original_root_moves_into_the_neighboring_edge(self):
        # All four vertical arcs cross the horizontal arc in the original code.
        # One is not separated in observations, one leaves support on extension,
        # and the last one is outside the chart even at the central root.
        paths = torch.zeros(5,4,3,dtype=torch.double)
        paths[0,:,0] = torch.arange(-3.,4.,2.)
        paths[1:,:,1] = paths[0,:,0]
        paths[1:,:,2] = paths.new_tensor([.25,0.,3.,4.])[:,None]
        packed = pack([paths])
        h = packed[0]
        bank = dict(base=synthetic(0.),point=synthetic(8.))
        mask = bank['base'].moe.gate(h)[:,0]>0
        pair = torch.tensor([[1,4],[1,4],[1,7],[1,10],[1,13]])
        t = h.new_full(pair.shape,.5)
        rows = list(chart(bank,0,packed,pair,t,1.,h,mask))
        self.assertEqual(len(rows),4)
        base,point,extended,shifted = rows
        for r in rows:
            self.assertEqual([r[f] for f in ('roots','n','available')],[4,3,3])
            self.assertEqual(r['separated'],r['valid'])
        self.assertEqual((base['support'],base['valid'],base['stable']),(3,2,2))
        self.assertEqual((point['before'],point['lost']),(2,2))
        self.assertEqual((extended['support'],extended['valid']),(2,1))
        self.assertEqual((shifted['before'],shifted['kept']),(1,1))
        for r in chart(bank,0,packed,pair[:0],t[:0],1.,h,mask):
            self.assertEqual(r['valid'],0)


if __name__=='__main__':
    unittest.main()
