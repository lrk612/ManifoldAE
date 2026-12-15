"""Held-out Lorenz contacts under gates sharing the same learned coordinates."""
import torch

from echo_gate import Echo
from report import table
from sector_split_eval import readout
from slope_fit import OUT,arguments,digest,key
from slope_pairs import contacts,handoffs,observations,verify_cases
from span_flow import lineage


TEST = 451198


def confirmed(cases,roots):
    """Only selected Hermite roots are re-solved. Both integrations must agree."""
    out = dict(ode_checked=len(cases),ode_unchecked=roots-len(cases))
    for r in cases:
        valid = (r['dense_valid'] and r['restart_valid'] and
                 all(abs(r['dense_'+k]-r['restart_'+k])<1.e-5 for k in 'uv'))
        top = valid and all(r[p+'_owner_a']==r[p+'_owner_b']==r['expert']
                            for p in ('dense','restart'))
        if valid!=r['confirmed'] or top!=r['confirmed_top']:
            raise ValueError('Inconsistent ODE validation or ownership')
    # A root may move across a ranking boundary during ODE refinement.
    out['ode_promoted'] = sum(not r['both_top'] and r['confirmed_top'] for r in cases)
    out['ode_demoted'] = sum(r['both_top'] and r['confirmed'] and not r['confirmed_top'] for r in cases)
    for flag,field in [('confirmed','ode_confirmed'),('confirmed_top','ode_top')]:
        good = [r for r in cases if r[flag]]
        worst = max((r['restart_distance'] for r in good),default=None)
        out[field] = len(good)
        out[field+'_max'] = worst
        for q in (5,10):
            out[field+f'_over{q:02d}'] = sum(r['restart_distance']>q/100 for r in good)
        # Distance alone does not lower-bound either individual endpoint error.
        out[field+'_forced'] = sum(min(r[p+'_distance']-r[p+'_decoded']
                                      for p in ('dense','restart'))>.10 for r in good)
        for r in cases:
            r['worst_'+flag] = int(r[flag] and r['restart_distance']==worst)
    return out


@torch.no_grad()
def evaluate(net,tracks,radius,parent):
    x = tracks.original
    unit = 1./float(radius)
    h,s,e,_ = readout(net,x.flatten(0,1),unit)
    summary,seams = handoffs(s.unflatten(0,x.shape[:2]),e.unflatten(0,x.shape[:2]),parent)
    stats,cases = contacts(net,h,s,x,parent,unit)
    # Union of the two worst candidate and two worst Top1 roots, not all roots.
    verify_cases(net,tracks,unit,TEST,cases)
    summary.update(stats,**confirmed(cases,stats['roots']))
    return dict(summary=[summary],contacts=cases,seams=seams)


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial):
    from weave_fit import Gate,POLICIES,prepare
    args = name,data_seed,seed,mode,trial
    stem = key(*args)
    folder = OUT/tag/stem
    if folder.exists():
        raise FileExistsError(folder)
    if name!='lorenz' or mode not in ('clean','diffusion'):
        raise ValueError('Lorenz only')
    ds,net,w,scale,radius,params = prepare(args)
    if (isinstance(net.moe.gate,Echo) or
            getattr(ds,'train_seed',20261207)!=(20261207 if data_seed==1 else data_seed)
            or set(params)!=set(POLICIES) or not float(radius)>0):
        raise ValueError('Expected a fresh prior and complete calibration on the training cloud')
    prior = net.moe.gate
    parent = lineage(prior,len(net.moe.experts))
    tracks = observations(ds,TEST)
    meta = dict(stem=stem,name=name,data_seed=data_seed,seed=seed,phase=mode,trial=trial,
                test_seed=TEST,tracks=digest(tracks.original),observations=digest(ds.high),
                weight=digest(w),radius=float(radius))
    output = dict(summary=[],contacts=[],seams=[])
    for policy in POLICIES:
        theta = params[policy]
        beta,alpha,multiplier = theta.tolist()
        info = dict(**meta,policy=policy,theta=digest(theta),beta=beta,alpha=alpha,multiplier=multiplier)
        try:
            net.moe.gate = Gate(net,w,scale,theta)
            result = evaluate(net,tracks,radius,parent)
        finally:
            net.moe.gate = prior
        row, = result['summary']
        row.update(k=len(parent),lineage=' '.join(map(str,parent.tolist())))
        for label,batch in result.items():
            output[label].extend(dict(**info,**r) for r in batch)
        print(stem,policy,row['top'],row['ode_top'],row['ode_top_max'],flush=True)
    folder.mkdir(parents=True,exist_ok=False)
    for label,batch in output.items():
        if batch:
            table(folder/(label+'.csv'),batch)


if __name__=='__main__':
    torch.set_num_threads(1)
    run(**vars(arguments().parse_args()))
