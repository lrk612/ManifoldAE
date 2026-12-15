"""Verify the K4D2 reference against the original readout and pair all generator seeds."""
import argparse
import math
from pathlib import Path

from drift_report import AFTER,BEFORE,CASES,FRESH,HERE,KS,LATE,LORENZ,WIDTH,prior
from report import rows,table
from segment_report import indexed,read,require,same


def collect(root,dest):
    out,gen = [],[]
    controls = ('v7','base','axis','center',*BEFORE,*AFTER,*WIDTH)
    seeds = [str(9501+i) for i in range(4)]+[str(9601+i) for i in range(4)]
    ks, = [r for r in rows(HERE/'results/matched_fields.csv') if r['name']=='ks' and r['model']=='v7']
    lorenz, = [r for r in rows(HERE/'results/output_mix.csv')
               if r['name']=='lorenz' and r['seed']=='1' and r['tag']=='base']
    for c,K in CASES.items():
        splits = KS if c=='ks' else LORENZ+FRESH+LATE
        grid = [('reference',t) for t in controls]+[(s,'v7') for s in splits]
        stats = indexed(read(root,'GIA',c,'reference'),('split','tag'),grid)
        heldout = {r['split']:r for r in prior(c,'readout') if r['tag']=='base'}
        width = next(int(r['K']) for r in prior(c,'training') if r['tag']=='center')
        for (s,t),r in stats.items():
            n = (1000 if c=='ks' else 20000) if s=='reference' else int(heldout[s]['n'])
            require(int(r['n'])==n and int(r['K'])==(4 if t=='v7' else K if t=='base' else width)
                    and 0<=float(r['noisy_check'])<1.e-5,'Unexpected dimensions or Soft output.')
            for f in ('hard','soft'):
                require(0<float(r[f])<=float(r[f+'_max'])<math.inf,'Invalid reconstruction.')
            out.append(dict(case=c,**r))
        ref = stats['reference','v7']
        same(ref,ks if c=='ks' else lorenz,('ts',))
        if c=='ks':
            same(ref,dict(soft=ks['soft_nrmse'],hard=ks['hard_nrmse']),('soft','hard'))
        else:
            same(ref,dict(soft=lorenz['output_rms']),('soft',))
    l8 = {r['split']:r for r in out if r['case']=='l8' and r['tag']=='v7'}
    for r in out:
        if r['case']=='l23' and r['tag']=='v7':
            same(r,l8[r['split']],('ts','n','soft','hard','soft_max','hard_max'))
    for c in ('ks','l8'):
        a = read(root,'GGB',c,'reference_samples')
        if c=='l8':
            a += read(root,'GGC',c,'reference_samples')
        data = indexed(a,('seed',),[(s,) for s in ['20261129',*seeds]])
        for (s,),r in data.items():
            require(r['tag']=='v7' and r['K']=='4' and r['name']==('ks' if c=='ks' else 'lorenz')
                    and all(0<float(r[k])<math.inf for k in ('soft_w1','hard_w1')),
                    'Invalid reference samples.')
            gen.append(r)
        control = data['20261129',]
        if c=='ks':
            same(control,ks,('soft_w1','hard_w1'))
        else:
            same(control,dict(soft_w1=lorenz['output_w1']),('soft_w1',))
    dest.mkdir(exist_ok=True,parents=True)
    table(dest/'drift_reference.csv',out)
    table(dest/'drift_reference_samples.csv',gen)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
