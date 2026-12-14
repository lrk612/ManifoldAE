"""Check dense Hermite brackets and accounting for new versus removed contacts."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from chart_boundary import interpolate,locate
    from segment_contact import brackets,subdivisions
    from segment_report import counts,indexed,COUNTS


class ContactTests(unittest.TestCase):
    def test_two_hidden_switches(self):
        a = torch.tensor([[1.,0.]],dtype=torch.double)
        b = torch.tensor([[0.,1.]],dtype=torch.double)
        data = a,a+b,-8*a+b,8*a+b
        curve,v = subdivisions(data,8)
        owner = (curve[:,:,0]<0.).long()
        pair,pieces,stats = brackets(curve,v,owner)
        self.assertEqual(stats,dict(switches=0,brackets=2,hidden=2,multi=1))
        self.assertEqual(pair.tolist(),[[0,1],[1,0]])
        p,dir,valid,err = locate(lambda x:torch.stack((x[:,0],-x[:,0]),1),pieces,pair,'hermite')
        self.assertTrue(valid.all())
        self.assertLess(err,1.e-8)
        self.assertAlmostEqual(float(p[0,1]+p[1,1]),1.)
        self.assertLess(float(dir[0,0]),0.)
        self.assertGreater(float(dir[1,0]),0.)

    def test_subcurve_matches_original_derivative(self):
        data = tuple(torch.randn(3,4,dtype=torch.double) for _ in range(4))
        path,v = subdivisions(data,5)
        owner = torch.tensor([[0,0,1,1,1,1],[1,1,1,1,1,0],[1,0,0,0,0,0]])
        _,cut,info = brackets(path,v,owner)
        self.assertEqual(info['hidden'],0)
        new,d = interpolate(cut,.31,'hermite')
        old,v = interpolate(data,(path.new_tensor([[1.],[4.],[0.]])+.31)/5.,'hermite')
        torch.testing.assert_close(new,old)
        torch.testing.assert_close(5*d,v)
        with self.assertRaises(ValueError):
            subdivisions(data,0)

    def test_no_crossing(self):
        x = torch.zeros(3,4,1)
        pair,_,stats = brackets(x,x,torch.tensor([[0]*4,[1]*4,[0]*4]))
        self.assertFalse(len(pair))
        self.assertEqual(stats['multi'],0)
        with self.assertRaises(ValueError):
            brackets(x,x[:,1:],torch.zeros(3,4,dtype=torch.long))

    def test_extra_and_missing_results(self):
        data = [dict(tag='a'),dict(tag='a')]
        with self.assertRaises(ValueError):
            indexed(data,('tag',),[('a',)])
        with self.assertRaises(ValueError):
            indexed(data[:1],('tag',),[('a',),('b',)])
        row = dict.fromkeys(COUNTS,0)
        row.update(tag='a',n=2,inside=3,removed=1,added=2)
        self.assertEqual(counts([row],'a')['added'],2)
        row['added'] = 1
        with self.assertRaises(ValueError):
            counts([row],'a')
