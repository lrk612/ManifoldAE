"""Check directed transition gains with known frames and independent forward derivatives."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import transition_gain as gain
    import seam_planes
    from verify import encode


def surface():
    def expert(sign):
        def chart(x):
            a,b,c = x.unbind(1)
            return torch.stack((a+sign*b*c,b+sign*c.sin()),1)
        def decode(z):
            u,v = z.unbind(1)
            return torch.stack((u,v,sign*u*v),1)
        return SimpleNamespace(encoder=chart,decoder=decode)
    base = SimpleNamespace(encode=lambda x,t:x/t,decode=torch.tanh)
    moe = SimpleNamespace(experts=[expert(1),expert(-1)],gate=lambda h:torch.stack((-h[:,0],h[:,0]),1))
    return SimpleNamespace(autoencoder=base,moe=moe)


class TransitionGainTests(unittest.TestCase):
    def test_tangent_normal_and_cancellation(self):
        # The last row has opposite signed inverse and normal contributions.
        B = torch.tensor([[1,0,0],[0,0,1],[0,0,1],[1,0,1]],dtype=torch.double).unsqueeze(2)
        T = (2*B[:1]).expand_as(B)
        E = B.new_tensor([[1.5,0,0],[.5,0,0],[.5,0,1],[1,0,-.5]]).unsqueeze(1)
        a = 2**-.5
        expected = dict(full=[2,1,5**.5,a],plane=[0,1,1,a],within=[2,0,2,0],
                        inverse=[2,0,0,a],leakage=[0,0,2,a],self_gain=[2,0,0,1],
                        normal_gain=[0,0,2,1],sigma_min=[2]*4,sigma_max=[2]*4)
        result = gain.split(B,T,E)
        for key,v in expected.items():
            torch.testing.assert_close(result[key],B.new_tensor(v))
        for source,target in ((B*0,T),(B,T*0)):
            with self.assertRaises(ArithmeticError):
                gain.split(source,target,E)

    def test_projectors_in_ambient_coordinates(self):
        B = torch.tensor([[[1,2],[0,3],[2,0],[1,-1]]],dtype=torch.double)
        T = B.new_tensor([[[1,2],[2,1],[0,-1],[-1,3]]])
        E = B.new_tensor([[[.5,0,-1,2],[0,.2,.5,-.3]]])
        P = T@torch.linalg.pinv(T)
        normal = torch.eye(4,dtype=B.dtype)-P
        result = gain.split(B,T,E)
        norm = torch.linalg.matrix_norm
        for key,op in [('self_gain',T@E@P-P),('normal_gain',T@E@normal)]:
            torch.testing.assert_close(result[key],norm(op,ord=2))
        for key,op in [('inverse',T@E@P-P),('leakage',T@E@normal)]:
            torch.testing.assert_close(result[key],norm(op@B)/norm(B))
        values = seam_planes.decompose(B,T,E@B)
        for key,v in zip(('full','plane','within'),values.T):
            torch.testing.assert_close(result[key],v)

    @torch.no_grad()
    def test_reverse_push_matches_composed_jvp(self):
        net = surface()
        x = torch.tensor([[-.8,.4,.3],[.1,-.2,.2],[.7,.3,-.1]],dtype=torch.double)
        src = torch.tensor([0,1,0])
        result = gain.evaluate(net,x,src,1-src,2,2.)
        for i,e in enumerate(net.moe.experts):
            a = x[src==i]
            y,B,_ = gain.push(net,i,a)
            target = net.moe.experts[1-i]
            def path(u):
                z = target.encoder(encode(net,u))
                return z,net.autoencoder.decode(target.decoder(z))
            for prefix,p in (('',y),('direct_',a)):
                q,T,E = gain.push(net,1-i,p)
                columns = []
                for v in B.unbind(2):
                    (_,out),(dz,dy) = torch.func.jvp(path,(p,),(v,))
                    torch.testing.assert_close(q,out)
                    torch.testing.assert_close((E@v.unsqueeze(2)).squeeze(2),dz)
                    columns.append(dy)
                J = torch.stack(columns,2)
                torch.testing.assert_close(T@E@B,J)
                norm = torch.linalg.matrix_norm
                torch.testing.assert_close(result[prefix+'full'][src==i],norm(B-J)/norm(B))
                torch.testing.assert_close(result[prefix+'residual'][src==i],(p-q).norm(dim=1)/2)
        self.assertFalse(torch.allclose(result['full'],result['direct_full']))

    def test_groups_and_masked_peak(self):
        net = surface()
        track = torch.tensor([[[-.8,.4,.3],[.1,-.2,.2]]],dtype=torch.double)
        self.assertIsNone(gain.groups(net,track.abs()))
        x,src,dst,masks = gain.groups(net,track)
        self.assertEqual(src.tolist(),[0,1]*3)
        self.assertEqual(dst.tolist(),[1,0]*3)
        for j,part in enumerate(('beyond','inside','tie')):
            self.assertEqual(torch.where(masks[part])[0].tolist(),[2*j,2*j+1])
        torch.testing.assert_close(x[masks['tie'],0],x.new_zeros(2),atol=1.e-10,rtol=0.)
        stats = dict(full=x.new_tensor([9,8,1,2,3,.5]),direct_full=x.new_tensor([4,5,0,0,1,2]),
                     leakage=x.new_tensor([2,3,0,3,1,5]),inverse=x.new_tensor([0,0,0,2,1,0]),
                     margin=x.new_tensor([1,1,0,-1,1,1]))
        mask = ~masks['beyond']
        r = gain.summary(stats,mask,src,dst)
        self.assertEqual((r['n'],r['outside'],r['bad'],r['bad_leak'],r['bad_out'],r['direct_bad']),
                         (4,2,2,1,1,1))
        self.assertEqual((r['peak_src'],r['peak_dst'],r['full_peak'],r['leakage_peak']),(0,1,3.,1.))
        self.assertAlmostEqual(r['full_rms'],(14.25/4)**.5)
        self.assertEqual(gain.summary(stats,mask&~mask,src,dst),dict(n=0))
        stats['margin'][4] = float('nan')
        with self.assertRaises(ArithmeticError):
            gain.summary(stats,mask,src,dst)


if __name__=='__main__':
    unittest.main()
