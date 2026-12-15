"""Validate K=2d native field transfers before pooling three independent draws."""
from hashlib import sha256
from itertools import product
from math import isclose,isfinite
from statistics import mean
from struct import pack

from report import HERE,rows
from slope_draw_report import DRAWS,MODES
from span_report import check


POLICIES = ('metric','wide')
MODEL = ('name','seed','phase','d','k','nn','projection','observations','initial_model',
         'rng','gate_steps','weight','params')
CONTROLS = ('policy','train_n','theta','beta','alpha','multiplier')
PROTOCOL = ('draw','readout','n','steps','n_truth','target','initial','noise64','train_steps')


def references():
    def read(name):
        return [r for r in rows(HERE/'results'/f'echo_basis{name}.csv') if int(r['k'])==2*int(r['d'])]
    def stem(r):
        return '_'.join(r[k] for k in ('name','seed','phase'))
    rec,draws = read(''),read('_draws')
    scores = {stem(r):r for r in rec}
    samples = {(stem(r),r['draw'],r['readout']):r for r in draws}
    systems = ('lo','ks','fhn_stable','cylinder')
    expected = {'_'.join(t) for t in product(systems,('11','17','23'),('clean','diffusion'))}
    check(len(rec)==24 and set(scores)==expected,'field archive')
    check(len(draws)==len(samples)==72,'field noise archive')
    return scores,samples


def close(r,t,k):
    return isclose(float(r[k]),float(t[k]),rel_tol=2.e-5,abs_tol=2.e-6)


def validate(r,base):
    loc = r['name'],r['seed'],r['phase'],r['policy']
    b,a,g = (float(r[k]) for k in CONTROLS[-3:])
    check(all(map(isfinite,(b,a,g))) and b>=1 and a>=0 and 0<g<=1 and
          r['theta']==sha256(pack('<3d',b,a,g)).hexdigest(),('coefficients',loc))
    check(all(r[k]==base[k] for k in (*MODEL,'steps','trajectory','n_test','frames','unavailable'))
          and all(close(r,base,k) for k in ('factor','retained','projected_floor','oracle'))
          and r['steps']=='100000' and r['train_n']=='4096',('checkpoint',loc))
    n,k,s = int(r['frames']),int(r['k']),int(r['switches'])
    covered,bad,overlap,double = (int(r[k]) for k in ('covered','failed','overlap','double_ok'))
    check(1<=int(r['active'])<=k and 0<=int(r['changed'])<=n and int(r['n'])==n and
          int(r['n_test'])==min(n,1000) and int(r['edges'])==n-1 and
          0<=int(r['unavailable'])<=n-covered<=bad==int(r['bad'])<=n and
          0<=double<=min(overlap,covered) and 0<=overlap<=n and
          n+overlap<=int(r['points'])<=n+(k-1)*overlap,('coverage',loc))
    check(0<=int(r['inside'])<=s<n and 0<=int(r['fail'])==s-int(r['both_ok'])<=s and
          int(r['fail'])<=int(r['all_fail'])<=min(n-1,int(r['fail'])+2*bad),('switches',loc))
    gaps = ('gap95','gap_max','worst_error')
    if s:
        check(0<=float(r['gap95'])<=float(r['gap_max'])<=2*float(r['worst_error'])+2.e-6 and
              isfinite(float(r['worst_error'])) and (float(r['worst_error'])>.05)==(int(r['fail'])>0),loc)
    else:
        check(all(not r.get(k) for k in gaps),loc)
    check(all(0<=float(r['projected_floor'])<=float(r[m+'_nrmse'])+2.e-6<float('inf')
              for m in MODES),('reconstruction',loc))
    if r['policy']=='metric':
        check((b,a,g)==(1.,0.,1.) and int(r['changed'])==0 and
              all(r[k]==base[k] for k in ('active','failed','switches','both_ok')) and
              all(close(r,base,k) for k in ('soft_nrmse','hard_nrmse',*gaps) if base.get(k)),loc)
    if r['phase']=='diffusion':
        check(0<float(r['clock'])<.99 and close(r,base,'clock') and
              all(0<=float(r[m+'_delta'])<1.e-8 for m in MODES),loc)
    else:
        check(not r['clock'] and all(not r.get(m+'_delta') for m in MODES),loc)


def collect(src):
    scores,samples = references()
    folder = src/'weaveField'
    for name,labels in [('scores',set(scores)),('samples',{k for k in scores if k.endswith('_diffusion')})]:
        check({p.parent.name for p in folder.glob('*/'+name+'.csv')}==labels,('field jobs',name))
    out = dict(field=[],field_draws=[])
    for label,base in scores.items():
        batch = rows(folder/label/'scores.csv')
        check(sorted(r['policy'] for r in batch)==sorted(POLICIES),label)
        index = {r['policy']:r for r in batch}
        for r in batch:
            validate(r,base)
            for m in MODES:
                r[m+'_w1'] = ''
        if base['phase']=='diffusion':
            draws = rows(folder/label/'samples.csv')
            check(sorted((r['policy'],r['draw'],r['readout']) for r in draws)==
                  sorted(product(POLICIES,DRAWS,MODES)),('noise pairing',label))
            for r in draws:
                ref = samples[label,r['draw'],r['readout']]
                own = index[r['policy']]
                check(all(r[k]==own[k] for k in (*MODEL,*CONTROLS)) and
                      all(r[k]==ref[k] for k in PROTOCOL) and r['n']=='192' and r['steps']=='100'
                      and r['train_steps']==own['steps'] and int(r['n_truth'])==min(192,int(own['frames']))
                      and close(r,own,'clock') and close(r,own,'factor') and 0<float(r['w1'])<float('inf')
                      and (r['policy']!='metric' or r['w1']==ref['w1']),('field sample',label))
            for policy,m in product(POLICIES,MODES):
                score = mean(float(r['w1']) for r in draws if r['policy']==policy and r['readout']==m)
                if policy=='metric':
                    check(isclose(score,float(base[m+'_w1']),abs_tol=1.e-12),label)
                index[policy][m+'_w1'] = score
            out['field_draws'].extend(draws)
        out['field'].extend(batch)
    return out
