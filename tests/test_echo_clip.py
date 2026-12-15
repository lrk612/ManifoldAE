"""Separate topology failures of the clipped disk from local neural collisions."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import echo_clip as clip


class TestEchoClip(unittest.TestCase):
    def test_disconnected_domain_and_fold(self):
        z = np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.],[3.,0.],[4.,0.],[4.,1.]])
        scores = np.tile([1.,0.],(len(z),1))
        tri = np.array([[0,1,2],[0,2,3]])
        def inspect(faces):
            return clip.disk.check(faces,scores,z,0,0.)
        self.assertEqual(clip.reason(inspect(tri)),'pass')
        disconnected = inspect(np.vstack((tri,[4,5,6])))
        self.assertEqual(clip.reason(disconnected),'components+euler+boundaries')
        self.assertFalse(disconnected['folds'])
        z[3] = [.7,.3]
        fold = inspect(tri)
        self.assertTrue(fold['disk'])
        self.assertEqual(clip.reason(fold),'folds')
        with self.assertRaises(ValueError):
            clip.reason(dict(fold,pl_pass=1))

    def test_recheck_archive_and_reject_corruption(self):
        obs = torch.ones(5,64)
        meta = dict(name='klein',data_seed=1,seed=11,mode='diffusion',trial=7,k=8,
                    observations=clip.digest(obs),weight='test',cohort='paired')
        def mesh(net,name,n,margin,seed):
            return [dict(expert=k,domain=d,n=n,name=name,margin=margin if d=='U' else 0.,
                         components=1,euler=1,boundaries=1,split_links=0,uncertain=0,
                         folds=0,degenerate=0,contacts=0,disk=1,pl_pass=1,pieces=40)
                    for d in ('A','U') for k in range(8)]
        ref = {f'{d}_pl_{field}':value for d in ('A','U') for field,value in
               {'pieces':320,'pass':8,'folds':0,'contacts':0,'degenerate':0,'uncertain':0}.items()}
        raw = [dict(grid=384,expert=k,probes=1296,vertex_sigma_min=.03,collision=0,singular=0)
               for k in range(8)]
        with patch.object(clip,'starting',return_value='base'),patch.object(clip,'load',return_value='net'),\
             patch.object(clip,'source',return_value=SimpleNamespace(high=obs)),\
             patch.object(clip,'install',return_value={'weight':'test'}),\
             patch.object(clip,'metadata',return_value=meta),patch.object(clip,'rows',return_value=[ref]),\
             patch.object(clip.disk,'evaluate',side_effect=mesh),patch.object(clip,'scan',return_value=raw) as scan,\
             patch.object(clip,'table') as write,patch.object(Path,'mkdir'):
            args = ('klein',1,11,'diffusion',7)
            clip.run('testClip',*args)
            scan.assert_called_once_with('net',*args,384)
            records,hits = [a.args[1] for a in write.call_args_list]
            self.assertEqual((len(records),len(hits)),(32,8))
            with self.assertRaisesRegex(ValueError,'archived'):
                clip.validate(records,hits,dict(ref,U_pl_pass=7),meta)
            with self.assertRaisesRegex(ValueError,'repeated'):
                clip.validate(records[:-1]+records[-2:-1],hits,ref,meta)
            with self.assertRaisesRegex(ValueError,'neural search'):
                clip.validate(records,[dict(hits[0],collision=1),*hits[1:]],ref,meta)
            with self.assertRaisesRegex(ValueError,'Klein'):
                clip.run('testClip',*args[:-1],4)
