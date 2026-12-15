"""An equal-volume diagnostic cannot silently change a prediction or a physical path."""
from itertools import product
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from echo_controls import FRESH,TEST,check_hold,check_noise


REF = dict(name='lorenz',seed='11',data_seed='1',mode='diffusion',weight='x',k=8,
           scale=1,radius=1,trial=1)


def control():
    row = dict(**REF,n=20000,tracks=10,edges=19990,unavailable=0,changed=0,
               arm='metric',rescued=0,damaged=0,observations='a'*64,soft=.01,hard=.01)
    for key in ('before','after'):
        stats = dict(covered=20000,bad=0,overlap=68,points=20068,double_ok=65,inside=4,
                     switches=5,fail=1,worst=.06,soft=.01,hard=.01)
        row.update({key+'_'+f:v for f,v in stats.items()})
    for group,n,f in [('both',5,1),('left',0,0),('right',0,0),('neither',19985,0),
                      ('union',5,1),('all',19990,1)]:
        counts = dict(edges=n,before_fail=f,after_fail=f,rescued=0,damaged=0)
        row.update({group+'_'+k:v for k,v in counts.items()})
    ref = dict(row,after_overlap=67)
    batch = []
    for seed in (TEST,FRESH):
        for arm,width in [('metric',.5),('matched',.505)]:
            batch.append(dict(ref if arm=='metric' else row,arm=arm,test_seed=seed,width=width,
                              observations='a'*64 if seed==TEST else 'b'*64))
    return ref,batch


def noisy():
    meta = dict(**REF,switch=.75,learned=4096,observations='x'*64,noise='z'*64,n=5000,test_seed=TEST)
    for key in ('mid','end','independent_mid','independent_end'):
        meta[key+'_changed'] = 2
        meta[key+'_delta'] = 0.
    return [dict(**meta,time=t,adapter=a,policy=p,changed=0,confidence=.9,occupied=6,soft=.02,hard=.01)
            for t,a,p in product((.87,.95,.98,.99),('constant','tempered'),('prior','constant','tempered'))]


class TestEchoControls(unittest.TestCase):
    def test_matched_overlap_and_distinct_holdout(self):
        ref,batch = control()
        check_hold(batch,ref,{})
        for update in [dict(observations='a'*64),dict(after_overlap=67),
                       dict(soft=.2),dict(all_after_fail=2),dict(test_seed=TEST)]:
            with self.assertRaises(ValueError):
                check_hold([*batch[:-1],dict(batch[-1],**update)],ref,{})

    def test_fixed_noise_and_endpoint(self):
        batch = noisy()
        check_noise(batch,REF,{})
        for update in [dict(soft=.3),dict(end_delta=1.e-4),dict(confidence='nan'),
                       dict(noise='y'*64),dict(time=.98)]:
            with self.assertRaises(ValueError):
                check_noise([*batch[:-1],dict(batch[-1],**update)],REF,{})
        with self.assertRaises(ValueError):
            check_noise(batch,REF,{'paired_noise':'other'})
