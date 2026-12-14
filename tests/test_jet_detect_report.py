"""Synthetic sparse-detector reports and nonlinear crossing refinement."""
import csv
from itertools import product
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import jet_detect_report as report
    from jet_detect import refine


def samples(splits,K):
    data = []
    for s,d,m,k in product(splits,(1,2),('line','cubic','hermite','quintic','polished'),range(K)):
        parts = (1,8) if m=='line' else (16,) if m=='polished' else (4,8,16)
        for p in parts:
            # Two matched pairs may contain three close roots. Polishing drops a pair.
            cut = int(m=='polished')
            data.append(dict(split=s,stride=d,method=m,parts=p,expert=k,gold=2+k,
                             estimated=3-cut,matched=2-cut,roots=4+k,predicted=5-cut,close=3-cut))
    return data


def write(path,data):
    with path.open('w',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f,fieldnames=data[0])
        writer.writeheader()
        writer.writerows(reversed(data))


def source(root):
    for case,K in [('ks',4),('ksd',4),('l8',8),('l23',23)]:
        folder = root/'studyKM'/case
        folder.mkdir(parents=True)
        splits,n = (('bursts','val_bursts'),4280) if case.startswith('ks') else (
            ('20270725','20270801'),9990)
        write(folder/'detector.csv',samples(splits,K))
        write(folder/'hidden.csv',[dict(split=s,method=m,n=n,rms=.02,maximum=.08,p95=.05)
                                   for s,m in product(splits,('line','hermite','cubic','quintic'))])


class JetDetectReportTests(unittest.TestCase):
    def test_collect_sums_charts_but_keeps_strides_and_splits_separate(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source(root)
            dest = root/'results'
            counts,errors = report.collect(root,dest)
            self.assertEqual((len(counts),len(errors)),(192,32))
            idx = {(r['case'],r['split'],r['stride'],r['method'],r['parts']):r for r in counts}
            self.assertEqual(len(idx),len(counts))
            self.assertEqual(idx['ks','val_bursts',2,'polished',16],dict(
                case='ks',split='val_bursts',stride=2,method='polished',parts=16,
                gold=14,estimated=8,matched=4,roots=22,predicted=16,close=8))
            self.assertEqual(idx['l23','20270725',1,'quintic',16]['close'],69)
            for name,records in [('detector',counts),('hidden',errors)]:
                self.assertEqual(report.rows(dest/f'jet_{name}.csv'),
                                 [{k:str(v) for k,v in r.items()} for r in records])

    def test_chart_level_bounds_and_polishing_cannot_add_candidates(self):
        def check(data):
            with patch.object(report,'rows',return_value=data):
                return list(report.detector(Path('.'),['a'],1))
        data = samples(['a'],1)
        self.assertEqual(len(check(data)),24)
        row = next(i for i,r in enumerate(data) if r['method']=='polished')
        empty = data.copy()
        empty[row] = dict(data[row],estimated=0,predicted=0,matched=0,close=0)
        self.assertEqual(len(check(empty)),24)
        for changes in [dict(close=-1),dict(close=4),dict(matched=0),dict(matched=3),
                        dict(gold=3),dict(roots=5),dict(predicted=1),dict(estimated=4,predicted=5),
                        dict(predicted=6),dict(estimated='nan')]:
            changed = data.copy()
            changed[row] = dict(data[row],**changes)
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                check(changed)
        for incomplete in [data[:-1],data+[data[0]]]:
            with self.assertRaises(ValueError):
                check(incomplete)

    def test_invalid_hidden_metrics_and_unpaired_controls(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source(root)
            for case in ('ksd','l23'):
                path = root/'studyKM'/case/'hidden.csv'
                original = report.rows(path)
                # A valid but different RMS must fail the cross-model check.
                write(path,[dict(original[0],rms=.03),*original[1:]])
                with self.assertRaisesRegex(ValueError,'hidden-frame control'):
                    report.collect(root,root/'results')
                write(path,original)
            for changes in [dict(n=9991),dict(rms=-1),dict(maximum='inf'),
                            dict(p95='nan'),dict(p95=.09),dict(rms=0)]:
                write(path,[dict(original[0],**changes),*original[1:]])
                with self.subTest(changes=changes),self.assertRaisesRegex(ValueError,'hidden-frame errors'):
                    list(report.hidden(path.parent,report.LORENZ,9990))

    def test_refine_solves_nonlinear_crossing_and_rejects_false_hits(self):
        expert = SimpleNamespace(encoder=lambda h:h[:,:2])
        net = SimpleNamespace(autoencoder=SimpleNamespace(encode=lambda x,s:x/s),
                              moe=SimpleNamespace(experts=[expert],gate=lambda h:h[:,2:3]))
        # All arcs have x=t. Only the first parabola intersects the line at
        # an interior transverse point with distinct observations.
        coeff = torch.tensor([[[0.,0.,1.],[1.,0.,0.],[0.,0.,0.]],
                              [[0.,-.25,2.],[1.,0.,0.],[0.,1.,0.]],
                              [[0.,-.25,1.],[1.,0.,0.],[0.,1.,0.]],
                              [[0.,.25,2.],[1.,-1.,0.],[0.,1.,0.]],
                              [[0.,0.,2.],[1.,1.,0.],[0.,0.,0.]]],dtype=torch.double)
        pair = torch.tensor([[0,1],[0,1],[0,2],[0,3],[0,4]])
        t = coeff.new_tensor([[.3,.4],[.7,.65],[.45,.45],[.5,.5],[.2,.2]])
        actual = refine(net,0,coeff,pair,t,1.)
        torch.testing.assert_close(actual,(pair[:1],coeff.new_tensor([[.5,.5]])))
        torch.testing.assert_close(refine(net,0,coeff,pair[:0],t[:0],1.),(pair[:0],t[:0]))


if __name__=='__main__':
    unittest.main()
