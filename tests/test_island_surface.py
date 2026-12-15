"""Check surface split selection, mesh conflicts and held-out evaluation."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import island_surface as surface


class TestIslandSurface(unittest.TestCase):
    def test_pl_distance_uses_intersection_vertices(self):
        # The smaller triangle lies inside the other with opposite orientation.
        # Only one corner exceeds .1 R. A centroid test would miss it.
        z = np.array([[0.,0.],[2.,0.],[0.,2.],[.1,.1],[.1,.9],[.9,.1]])
        x = np.c_[z,[0.,0.,0.,0.,.18,0.]]
        faces = np.arange(6).reshape(2,3)
        distances = list(surface.overlap_distances(x,faces,z))
        np.testing.assert_allclose(np.concatenate(distances),[.18],atol=1.e-12)
        # Moving the second triangle outside leaves only a boundary contact.
        z[3:] = [[0.,0.],[-1.,0.],[0.,1.]]
        self.assertEqual(list(surface.overlap_distances(x,faces,z)),[])

    def test_nonincident_nondegenerate_faces_only(self):
        z = np.array([[0.,0.],[1.,0.],[0.,1.],[1.,0.],[0.,1.],[2.,-1.]])
        faces = np.array([[0,1,2],[0,3,4],[3,4,5]])
        self.assertEqual(list(surface.overlap_distances(z,faces,z)),[])
        self.assertEqual(list(surface.overlap_distances(z,faces[:0],z)),[])

    def test_no_training_on_unmatched_data(self):
        with patch.object(surface,'read',return_value={'meta':{'observations':'different'}}), \
             patch.object(surface,'prepare',return_value=(None,torch.zeros(5000,64))), \
             patch.object(surface.learn,'train') as train:
            with self.assertRaisesRegex(ValueError,'observations'):
                surface.train('test','klein','clean',11,'cpu')
            train.assert_not_called()

    def test_nontrigger_keeps_only_base_and_uses_both_grids(self):
        with tempfile.TemporaryDirectory() as root,patch.object(surface,'OUT',Path(root)), \
             patch.object(surface,'model') as model,patch.object(surface,'measure') as measure:
            key = 'test','klein','clean',11
            folder = surface.location(*key)
            folder.mkdir(parents=True)
            row = dict(arm='difference',selected=0,added=0,observations='x',steps=3000,k=4)
            surface.table(folder/'training.csv',[row])
            net = model.return_value.double.return_value
            net.data_seed,net.moe.n_experts = 1,4
            measure.side_effect = lambda m,name,n: (dict(grid=n,hard=0.,U_over10=0),[dict(expert=1)])
            surface.audit(*key)
            self.assertEqual([r['grid'] for r in surface.rows(folder/'geometry.csv')],['96','192'])
            model.assert_called_once_with(folder,'klein','difference')
            with self.assertRaises(FileExistsError):
                surface.audit(*key)

    def test_missing_selected_arm_and_path_escape(self):
        with tempfile.TemporaryDirectory() as root,patch.object(surface,'OUT',Path(root)):
            key = 'test','torus','diffusion',17
            folder = surface.location(*key)
            folder.mkdir(parents=True)
            surface.table(folder/'training.csv',[dict(arm='difference',selected=1)])
            with self.assertRaisesRegex(ValueError,'unpaired'):
                surface.audit(*key)
            with self.assertRaises(ValueError):
                surface.location('../outside',*key[1:])
