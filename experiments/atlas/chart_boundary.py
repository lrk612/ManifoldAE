"""Distinguish finite-step endpoint failures from pairwise ties along a path."""
import copy
import math
import torch

from chart_tracks import training,variants
from connected_fit import inputs
from pilot import OUT
from readout_eval import splits
from report import table
from step_eval import arguments
from verify import encode


def segments(tracks,a,b):
    """Unit-time Hermite data. Use one-sided velocities at trajectory endpoints."""
    x,y = tracks[a,b],tracks[a,b+1]
    prev = tracks[a,(b-1).clamp_min(0)]
    succ = tracks[a,(b+2).clamp_max(tracks.shape[1]-1)]
    u = torch.where((b>0)[:,None],(y-prev)*.5,y-x)
    v = torch.where((b+2<tracks.shape[1])[:,None],(succ-x)*.5,y-x)
    return x,y,u,v


def interpolate(data,t,policy):
    x,y,u,v = data
    d = y-x
    if policy=='line':
        return x+t*d,d
    if policy!='hermite':
        raise ValueError(policy)
    p,q = 3*d-2*u-v,u+v-2*d
    return x+t*(u+t*(p+t*q)),u+t*(2*p+3*t*q)


def locate(scores,data,pair,policy):
    """One bracketed root of score_i-score_j. Count higher-scoring third charts."""
    def delta(x):
        s = scores(x)
        f = s.gather(1,pair)
        return f[:,0:1]-f[:,1:2],s.amax(1)-f.amin(1)
    x,y = data[:2]
    lo,hi = x.new_zeros((len(x),1)),x.new_ones((len(x),1))
    if (delta(x)[0]<0).any() or (delta(y)[0]>0).any():
        raise ValueError('Pair is not bracketed in double precision.')
    for _ in range(38):
        mid = (lo+hi)*.5
        positive = delta(interpolate(data,mid,policy)[0])[0]>0
        lo,hi = torch.where(positive,mid,lo),torch.where(positive,hi,mid)
    p,v = interpolate(data,(lo+hi)*.5,policy)
    err,margin = delta(p)
    if not torch.isfinite(margin).all() or err.abs().max()>1.e-8:
        raise ArithmeticError('Unresolved gate equality.')
    valid = margin<=1.e-8
    if (v[valid].norm(dim=1)<1.e-12).any():
        raise ArithmeticError('Degenerate tangent.')
    return p,torch.nn.functional.normalize(v,dim=1),valid,float(err.abs().max())


def branches(net,x,pair,v=None):
    """Evaluate only the requested branches, with one unit-speed JVP if supplied."""
    y = x.new_empty(len(x),2,x.shape[1])
    dy = torch.empty_like(y)
    for k in pair.unique().tolist():
        r,c = torch.where(pair==k)
        def rec(u):
            return net.autoencoder.decode(net.moe.experts[k](encode(net,u))[0])
        if v is None:
            y[r,c] = rec(x[r])
        else:
            y[r,c],dy[r,c] = torch.func.jvp(rec,(x[r],),(v[r],))
    if not torch.isfinite(y).all() or (v is not None and not torch.isfinite(dy).all()):
        raise ArithmeticError('Nonfinite branch response.')
    return y if v is None else (y,dy)


def endpoints(net,data,pair,inside,unit):
    x = torch.stack(data[:2],1)
    out = branches(net,x.flatten(0,1),pair.repeat_interleave(2,dim=0)).unflatten(0,(-1,2))
    error = (out-x[:,:,None]).norm(dim=-1)*unit
    bad = error>.05
    fail = bad.any((1,2))
    in_bad = (bad&inside).any((1,2))
    return fail,dict(fail=int(fail.sum()),fail_inside=int(in_bad.sum()),
                     only_outside=int((fail&~in_bad).sum()),
                     failed_owner=int(bad.diagonal(dim1=1,dim2=2).any(1).sum()),
                     side_max=float(error.max()),gap_max=float((out[:,:,0]-out[:,:,1]).norm(dim=2).max()*unit))


def measure(net,root,pair,unit,fail):
    p,v,ok,err = root
    if not ok.any():
        raise ArithmeticError('No visible pairwise tie.')
    y,dy = branches(net,p[ok],pair[ok],v[ok])
    side = (y-p[ok,None]).norm(dim=2).amax(1)*unit
    bad = side>.05
    summary = dict(valid=int(ok.sum()),interrupted=int((~ok).sum()),eq_error=err,
                   tie_fail=int(bad.sum()),endpoint_only=int((fail[ok]&~bad).sum()),
                   tie_only=int((bad&~fail[ok]).sum()),both_failed=int((bad&fail[ok]).sum()),
                   interrupted_fail=int((fail&~ok).sum()))
    for name,w in [('tie_side',side),('tie_gap',(y[:,0]-y[:,1]).norm(dim=1)*unit),
                   ('velocity_gap',(dy[:,0]-dy[:,1]).norm(dim=1)),
                   ('velocity_error',(dy-v[ok,None]).norm(dim=2).amax(1))]:
        summary[name+'_p95'],summary[name+'_max'] = float(w.quantile(.95)),float(w.max())
    return summary


@torch.no_grad()
def probe(models,tracks,scale):
    ref = models['base']
    def scores(x):
        return ref.moe.gate(encode(ref,x))
    logits = torch.cat([scores(u) for u in tracks.flatten(0,1).split(512)]).unflatten(0,tracks.shape[:2])
    if not torch.isfinite(logits).all() or not math.isfinite(scale) or scale<=0:
        raise ValueError('Invalid scores or scale.')
    owner = logits.argmax(-1)
    a,b = torch.where(owner[:,:-1]!=owner[:,1:])
    if not len(a):
        raise ValueError('No switches in this split.')
    pair = torch.stack((owner[a,b],owner[a,b+1]),1)
    data = segments(tracks,a,b)
    s = torch.stack((logits[a,b],logits[a,b+1]),1)
    inside = s.amax(2,keepdim=True)-s.gather(2,pair[:,None].expand(-1,2,-1))<.5
    unit = scale/math.sqrt(tracks.size(2))
    roots = {p:locate(scores,data,pair,p) for p in ('line','hermite')}
    for tag,net in models.items():
        fail,stats = endpoints(net,data,pair,inside,unit)
        for policy,root in roots.items():
            yield dict(tag=tag,policy=policy,switches=len(pair),inside=int(inside.all((1,2)).sum()),
                       **stats,**measure(net,root,pair,unit,fail))


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag/'boundary.csv'
    if cfg.sample or dest.exists():
        raise ValueError(dest)
    net,_,x,scale,_,ds = inputs(cfg)
    models,_ = variants(net.eval().requires_grad_(False),x,training(cfg,x))
    models = {k:copy.deepcopy(m).double() for k,m in models.items()}
    rows = []
    for split,tracks in splits(cfg,ds):
        for r in probe(models,tracks.double(),scale):
            print(split,r['tag'],r['policy'],r['fail'],r['only_outside'],r['tie_fail'],r['tie_gap_max'],flush=True)
            rows.append(dict(name=cfg.name,split=split,**r))
    dest.parent.mkdir(exist_ok=True,parents=True)
    table(dest,rows)


if __name__=='__main__':
    run(arguments())
