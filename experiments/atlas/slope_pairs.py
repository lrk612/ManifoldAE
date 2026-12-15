"""Small, independent Lorenz counterexample audit. No training or weight changes."""
from functools import lru_cache

import numpy as np
import torch

from report import HERE,rows
from basin_replay import reference
from flow_witness import segment,evaluate as ode_root
from join_collision import brackets
from origin_fit import digest
from sector_contact import roots
from sector_split_eval import band,combine,readout
from span_flow import Tracks,lineage,inspect


_cache = {}


def observations(ds,split):
    # Ten held-out starts. The shared ODE cache in flow_witness is keyed by seed.
    train = getattr(ds,'train_seed',20261207)
    if split in (train,451172,451174,451175,451177):
        raise ValueError('Need independent initial states for the new scan')
    key = (train,split,digest(ds.high),digest(torch.as_tensor(ds.projection_matrix)),
           digest(torch.as_tensor(ds.trajectories)),np.asarray(getattr(ds,'stats',())).tobytes())
    if key not in _cache:
        _cache.clear()
        _cache[key] = Tracks(ds,split)
    return _cache[key]


@lru_cache(maxsize=1)
def references():
    # Source ID only: an old chart number cannot index an independently fitted atlas.
    cases = []
    for r in reference():
        cases.append(dict(r,source='quarter'))
    for r in rows(HERE/'results/chord_transfer_charts.csv'):
        if (r['mode']=='diffusion' and r['arm']=='difference' and r['confirmed']=='1'
                and float(r['restart_distance'])-float(r['restart_decoded'])>.10):
            cases.append(dict(r,source='severe',first=r['top_first'],second=r['top_second'],
                              u=r['restart_u'],v=r['restart_v'],distance=r['restart_distance']))
    if len(cases)!=32+29:
        raise ValueError('Changed witness cohort')
    return cases


@lru_cache(maxsize=128)
def restart(seed,index,t):
    return segment(seed,index,True)(t)


def replay(net,tracks,unit,parent,data_seed,seed):
    output = []
    for r in references():
        if (int(r['data_seed']),int(r['seed']))!=(data_seed,seed):
            continue
        i,j,u,v = int(r['first']),int(r['second']),float(r['u']),float(r['v'])
        old = int(r['test_seed'])
        states = np.stack([restart(old,i,u),restart(old,j,v)])
        x = torch.from_numpy((states-tracks.mean)/tracks.sd)@tracks.projection
        dist = float((x[0]-x[1]).norm())*unit
        if abs(dist-float(r['distance']))>1.e-7:
            raise ValueError('Different physical collision or training scale')
        h,s,e,_ = readout(net,x,unit)
        a,b = s.argmax(1).tolist()
        left,right = float(e[0,a]),float(e[1,b])
        common = torch.where(band(s).all(0))[0].tolist()
        good = max(left,right)<.05
        # Compare codes only within a chart shared by both observations.
        gaps = [float(net.moe.experts[k].encoder(h).diff(dim=0).norm()) for k in common]
        output.append(dict(source=r['source'],source_seed=old,expert=r['expert'],first=i,second=j,
                           u=u,v=v,point=r.get('point',digest(x)),replay_point=digest(x),distance=dist,
                           src=a,dst=b,src_parent=int(parent[a]),dst_parent=int(parent[b]),
                           left=left,right=right,distinct=int(a!=b),shared=int(bool(common)),
                           accurate=int(good),isolated=int(good and a!=b and not common),
                           shared_gap=min(gaps,default=None),collision=int(any(g<1.e-9 for g in gaps))))
    return output


def handoffs(s,err,parent):
    counts,win,fail = inspect(s,err,parent)
    a,i = torch.where(win[:,:-1]!=win[:,1:])
    u,v = win[a,i],win[a,i+1]
    ids = torch.stack([u,v],1)
    candidate = band(s.flatten(0,1)).reshape_as(s)
    inside = (candidate[a,i,v]&candidate[a,i+1,u])
    worst = torch.maximum(err[a,i],err[a,i+1]).gather(1,ids).amax(1)
    good = ~fail[a,i]
    counts.update(safe=int((inside&good).sum()),both_ok=int(good.sum()),
                  both_max=float(worst.max()) if len(i) else None)
    cases = []
    for j in worst.argsort(descending=True)[:3].tolist():
        cases.append(dict(path=int(a[j]),index=int(i[j]),src=int(u[j]),dst=int(v[j]),
                          src_parent=int(parent[u[j]]),dst_parent=int(parent[v[j]]),
                          both=float(worst[j]),inside=int(inside[j]),safe=int(inside[j]&good[j])))
    return counts,cases


def contacts(net,h,s,tracks,parent,unit):
    """All nonincident candidate chords. A missing bracket is not a proof of injectivity."""
    n,t = tracks.shape[:2]
    charts = s.size(1)
    mask = band(s).view(n,t,charts)
    segments = pairs = chords = 0
    hits = []
    for k,expert in enumerate(net.moe.experts):
        a,i = torch.where(mask[:,:-1,k]&mask[:,1:,k])
        ids = a*t+i
        segments += len(ids)
        pairs += len(ids)*(len(ids)-1)//2-int((ids.diff()==1).sum())
        starts = list(brackets(ids,expert.encoder(h),t))
        found = {}
        if starts:
            # One batched Newton refinement per chart instead of one per screening block.
            ij,uv = map(torch.cat,zip(*starts))
            chords += len(ij)
            for pair,r in roots(net,k,tracks,ij,uv,unit):
                found[pair] = dict(r,expert=k,parent=int(parent[k]))
        hits.append(found)
    total = n*(t-1)
    result = dict(segments=segments,skipped_segments=charts*total-segments,pairs=pairs,
                  skipped_pairs=charts*(total*(total-1)//2-n*(t-2))-pairs,
                  chords=chords,unrefined_pairs=pairs-chords,
                  roots=sum(map(len,hits)),rejected=chords-sum(map(len,hits)))
    selected = {}
    for owner,prefix in ((False,''),(True,'top_')):
        # Deduplicate siblings separately for candidate and both-Top1 roots.
        merged = combine(hits,parent,owner)
        ordered = sorted(merged.values(),key=lambda r:-r['distance'])
        result['top' if owner else 'hermite'] = len(ordered)
        result[prefix+'distance'] = max((r['distance'] for r in ordered),default=0.)
        for q in (5,10):
            result[prefix+f'over{q:02d}'] = sum(r['distance']>q/100 for r in ordered)
        for r in ordered[:2]:
            selected[r['expert'],r['first'],r['second']] = r
    return result,list(selected.values())


def verify_cases(net,tracks,unit,split,cases):
    """Check only the worst roots on the true flow, also restarting both short intervals."""
    for r in cases:
        start = np.array([r['u'],r['v']])
        for label,local in [('dense',False),('restart',True)]:
            curves = [segment(split,r[k],local) for k in ('first','second')]
            info = ode_root(net,r['expert'],curves,start,(tracks.mean,tracks.sd),tracks.projection.T,unit)
            r.update({label+'_'+k:v for k,v in info.items()})
        r['confirmed'] = int(r['dense_valid'] and r['restart_valid'] and
                             all(abs(r['dense_'+k]-r['restart_'+k])<1.e-5 for k in 'uv'))
        r['confirmed_top'] = int(r['confirmed'] and r['dense_both_top'] and r['restart_both_top'])


@torch.no_grad()
def evaluate(net,ds,data_seed,seed,mode,split):
    gate = net.moe.gate
    if (getattr(gate,'arm',None)!='metric' or mode not in ('clean','diffusion')
            or getattr(ds,'train_seed',20261207)!=(20261207 if data_seed==1 else data_seed)):
        raise ValueError('Expected the installed metric gate and matching Lorenz dataset')
    parent = lineage(gate.prior,len(net.moe.experts))
    tracks = observations(ds,split)
    x = tracks.original
    unit = 1/float((ds.high-ds.high.mean(0)).square().sum(1).mean().sqrt())
    h,s,e,_ = readout(net,x.flatten(0,1),unit)
    summary,seams = handoffs(s.unflatten(0,x.shape[:2]),e.unflatten(0,x.shape[:2]),parent)
    stats,cases = contacts(net,h,s,x,parent,unit)
    verify_cases(net,tracks,unit,split,cases)
    fixed = replay(net,tracks,unit,parent,data_seed,seed)
    summary.update(stats,tracks=digest(x),k=len(parent),lineage=' '.join(map(str,parent.tolist())),
                   ode_checked=len(cases),ode_unchecked=stats['roots']-len(cases),
                   ode_confirmed=sum(r['confirmed'] for r in cases),
                   ode_top=sum(r['confirmed_top'] for r in cases))
    for source in ('quarter','severe'):
        cohort = [r for r in fixed if r['source']==source]
        if not cohort:
            raise ValueError('Missing fixed collision pairs')
        summary[source] = len(cohort)
        for metric in ('accurate','isolated','shared','collision'):
            summary[source+'_'+metric] = sum(r[metric] for r in cohort)
    return dict(summary=summary,replay=fixed,contacts=cases,seams=seams)
