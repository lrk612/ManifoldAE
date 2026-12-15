"""Audit fixed switching denominators and the archived refined contact."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from echo_pair import archive,counts,crossing,decision,penalty


class TestEchoPair(unittest.TestCase):
    def test_conservation_and_nonfinite_errors(self):
        row = dict(name='circle',data_seed=1,seed=11,mode='clean',part='train',arm='cycle',
                   base='stress',scale=1,radius=1,n=5000,k=2,edges=21000,tracks=0,unavailable=0,
                   changed=1,rescued=1,damaged=0,before_bad=1,after_bad=0,before_covered=4999,
                   after_covered=5000,invalid=1,flagged=1,detected=1,candidates=5000,
                   soft=.01,hard=.01,before_soft=.02,before_hard=.02,risk_mae=.01,max_cost=.9)
        for side in ('before','after'):
            stats = dict(worst=.09 if side=='before' else .01,fail=int(side=='before'),inside=0,
                         switches=1,overlap=0,double_ok=0,points=5000,top_active=2,band_active=2,
                         top_components=2,band_components=2,top_off_main=0,band_off_main=0)
            row.update({side+'_'+k:v for k,v in stats.items()})
        for key,n,fail in [('both',1,1),('left',0,0),('right',0,0),('neither',20999,0),
                           ('union',1,1),('all',21000,1)]:
            stats = dict(edges=n,before_fail=fail,after_fail=0,rescued=fail,damaged=0)
            row.update({key+'_'+k:v for k,v in stats.items()})
        counts(row)
        for field,value in [('risk_mae','nan'),('both_rescued',0),('unavailable',1),
                            ('after_double_ok',1),('before_fail',0),('union_edges',2)]:
            with self.assertRaises(ValueError):
                counts(dict(row,**{field:value}))

    def test_recompute_paired_decisions_and_reject_changed_metric(self):
        # Use the published pair and synthetic predictions, never remote checkpoints.
        old = {(int(r['side']),int(r['chart'])):r for r in archive('basin_case') if r['arm']=='refined'}
        def values(field):
            return torch.tensor([[float(old[i,j][field]) for j in range(10)]
                                 for i in range(2)],dtype=torch.double)
        prior,err = -values('gap'),values('error')
        ref = dict(old[0,0],weight='fixed',scale='1',radius='2',k='10')
        records = []
        for arm,scores in [('prior',prior),('cycle',prior-penalty(err)),('metric',prior-penalty(err/2))]:
            for r in decision(scores,err,prior.argmax(1)):
                i,j = r['side'],r['chart']
                item = {**ref,**old[i,j],**r,'arm':arm,'cycle':float(err[i,j]),'metric':float(err[i,j]/2)}
                records.append({k:str(v) for k,v in item.items()})
        crossing(records,ref)
        for update in [dict(rescued='0'),dict(weight='other'),dict(point='other')]:
            with self.assertRaises(ValueError):
                crossing([*records[:-1],dict(records[-1],**update)],ref)
        with self.assertRaises(ValueError):
            crossing(records[:-1],ref)
