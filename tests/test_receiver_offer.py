"""Independent signed-routing and fixed-root accounting tests."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from receiver_offer import choose,Offer
    import receiver_audit
    from receiver_audit import count_roots


class Expert:
    def __init__(self,encoder,decoder):
        self.encoder,self.decoder = encoder,decoder

    def __call__(self,h):
        z = self.encoder(h)
        return self.decoder(z),z


def bank_entry(gaps,errors):
    # Two observations on either side of a center share the same source code.
    ae = SimpleNamespace(encode=lambda x,t:x/t,decode=lambda y:y)
    source = Expert(torch.round,lambda z:z)
    receiver = Expert(lambda h:h,lambda z:z+z.new_tensor(errors)[z.round().long()])
    def gate(h):
        return torch.cat([torch.zeros_like(h),h.new_tensor(gaps)[h.round().long()]],1)
    return SimpleNamespace(autoencoder=ae,moe=SimpleNamespace(gate=gate,experts=[source,receiver]))


class ReceiverOfferTests(unittest.TestCase):
    def test_completed_empty_audit_writes_a_header(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(receiver_audit,'tracks',return_value=[]):
            receiver_audit.measure(SimpleNamespace(),Path(folder),{},torch.ones(1,1),1.,None)
            header, = (Path(folder)/'roots.csv').read_text(encoding='utf8').splitlines()
            self.assertTrue(header.startswith('split,tag,expert,sites,n,top,'))
            self.assertIn('resolved',header.split(','))

    def test_choose_requires_whole_side_and_budget_slack(self):
        k = torch.tensor([0,0,0,2])
        s = torch.zeros(4,2,6,3,dtype=torch.double)
        e = torch.full_like(s,.1)
        e.scatter_(3,k[:,None,None,None].expand(-1,2,6,1),0.)
        e[0,0,:,1] = .05
        e[0,1,:,2] = .01
        s[0,1,:,2] = -1.  # Costlier but better reconstruction.
        e[1,:,:,1] = .01
        e[1,:,5,1] = .051
        e[2,:,:,1] = .01
        s[2,:,4,0] = 7.48  # Exclusion costs exactly 7.98.
        e[3,0,:,0] = .05
        rows,b,j = choose((k,None,s,e,None,None))
        self.assertEqual((rows.tolist(),b.tolist(),j.tolist()),([0,3],[1,0],[2,0]))

    def test_signed_span_and_attenuation(self):
        h = torch.tensor([[.2,-.3,.4,1.,.99],[.2,-.3,.4,1.,.2]],dtype=torch.double)
        raw = lambda v:v[:,:3]
        c,w,a = h.new_tensor([[1.]]),h.new_ones(1),h.new_tensor([[-100.,100.,0.]])
        gate = Offer(raw,c,w,a)
        change = gate(h)-raw(h)
        torch.testing.assert_close(change[0],h.new_tensor([-4.,4.,0.]))
        self.assertTrue(((change.amax(1)-change.amin(1))<=8.).all())
        self.assertTrue((change[1,:2].abs()<change[0,:2].abs()).all())
        torch.testing.assert_close(gate(h),torch.cat([gate(row) for row in h.split(1)]))
        torch.testing.assert_close(Offer(raw,c[:0],w[:0],a[:0])(h),raw(h))

    def test_receiver_learned_is_distinct_from_conflict_resolved(self):
        p = torch.tensor([[-.02],[.02],[.98],[1.02],[1.98],[2.02]],dtype=torch.double)
        gaps = [-1.,-1.,.5]
        old = bank_entry(gaps,[.1,0.,.1])
        fit = bank_entry(gaps,[0.,.1,.1])
        moved = bank_entry([.5,-1.,.2],[0.,.1,.1])
        a,b,c = count_roots(dict(base=old,fit=fit,moved=moved),0,p,1.)
        self.assertEqual((a['n'],a['never'],a['top']),(2,1,2))
        self.assertEqual((b['learned'],b['lost'],b['resolved'],b['removed']),(1,1,0,0))
        self.assertEqual((c['learned'],c['lost'],c['resolved'],c['both']),(1,1,1,1))
        self.assertEqual((c['removed'],c['added'],c['inside'],c['owned']),(1,1,2,1))
        self.assertEqual((c['never'],c['live_never'],c['inaccurate']),(1,2,1))

    def test_only_newly_active_roots_and_cache_guards(self):
        p = torch.tensor([[-.02],[.02]],dtype=torch.double)
        old,new = bank_entry([.5],[.1]),bank_entry([-.2],[.1])
        bank = dict(base=old,new=new)
        row, = count_roots(bank,0,p,1.)
        self.assertEqual((row['n'],row['never'],row['added'],row['live_never']),(0,0,1,1))
        self.assertEqual((row['top_added'],row['learned'],row['resolved']),(1,0,0))
        self.assertEqual(list(count_roots(bank,0,p[:0],1.)),[])
        with self.assertRaises(ValueError):
            list(count_roots(dict(base=old,new=bank_entry([-8.],[0.])),0,p,1.))
        new.moe.experts[0].encoder = lambda h:h
        with self.assertRaises(ValueError):
            list(count_roots(bank,0,p,1.))


if __name__=='__main__':
    unittest.main()
