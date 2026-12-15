"""Pathwise sensor offsets. Only the observations, never the physical targets, shift."""
from copy import deepcopy

import torch

from basin_fit import arguments,key
from report import table
from slope_bias import compare,predict,shifts
from slope_dense import Dense,brackets,cached
from span_flow import OUT,digest,encode,inspect,lineage,locate
from weave_fit import prepare
from weave_flow import TEST,Checked,predictions,root_hash


SEEDS = (9723,9771)
POLICIES = ('metric','wide')


def offsets(projection,n):
    yield 0,'none',projection.new_zeros(n,projection.size(1))
    for seed in SEEDS:
        for noise,bias in shifts(projection,n,seed):
            if noise!='none':
                yield seed,noise,bias


def grid(net,gates,points,bias,w,radius):
    """Share expert predictions and independently check both deployed gate scores."""
    n,m,_ = points.shape
    err = w.new_empty((n*m,len(net.moe.experts)))
    logits = {p:torch.empty_like(err) for p in gates}
    path = torch.arange(n,device=w.device).repeat_interleave(m)
    for i,x in enumerate(points.flatten(0,1).split(1024)):
        part = slice(i*1024,(i+1)*1024)
        h = encode(net,x+bias[path[part]])
        prior,risk,y = predictions(net,h,w)
        err[part] = (y-x[:,None]).norm(dim=2)/radius
        for policy,gate in gates.items():
            logits[policy][part] = gate(h,(prior,risk))
    if not torch.isfinite(err).all():
        raise ArithmeticError('Nonfinite physical error')
    return logits,err.view(n,m,-1)


def switches(net,gate,dense,win,bias,w,radius):
    # Keep the same batch order as weaveFlow for a bitwise clean-root check.
    items,layers,_ = brackets(win.cpu())
    records = []
    for b in items.to(w.device).split(512):
        if not len(b):
            continue
        offset = bias[b[:,0]]
        def score(x):
            return gate(encode(net,x+offset))
        x,_,frame,_,third = locate(dense,score,b)
        # Only the per-expert physical errors from predict are used here.
        _,errors = predict(net,x,offset,w,radius)
        side = errors.gather(1,b[:,3:]).amax(1)
        for row,t,j,e in zip(b.tolist(),frame.tolist(),third.tolist(),side.tolist()):
            path,lo,hi,src,dst = row
            records.append(dict(path=path,lo16=lo,hi16=hi,src=src,dst=dst,frame=t,third=j,error=e))
    ids = layers[16][0]
    events = [records[i] for i in ids.tolist() if records[i]['third']==-1]
    if not events or len(ids)!=int((win[:,1:]!=win[:,:-1]).sum()):
        raise ValueError('Incomplete physical switches')
    info = dict(root_hash=root_hash(records,ids),compound_1x=layers[1][1]['compound'],
                valid=len(events),interrupted=len(ids)-len(events),
                tie_fail=sum(v['error']>.05 for v in events),
                tie_side_max=max(v['error'] for v in events),**gate.audit(win.numel(),len(items)))
    return events,info


@torch.no_grad()
def evaluate(ds,net,w,scale,radius,params,device='cuda'):
    net = deepcopy(net).to(device=device,dtype=torch.double).eval().requires_grad_(False)
    w,scale = [torch.as_tensor(v,device=device,dtype=torch.double) for v in (w,scale)]
    radius = float(radius)
    tracks,native,identity = cached(ds,TEST)
    dense = Dense(tracks,device)
    x = torch.cat([v@dense.projection for v in native.to(w).flatten(0,1).split(1024)])
    points = x.view(*native.shape[:2],-1)
    parents = lineage(net.moe.gate,len(net.moe.experts)).to(device)
    meta = dict(test_seed=TEST,grid=16,trajectory=digest(tracks.original),states=identity,
                observations=digest(ds.high),weight=digest(w),radius=radius,k=len(parents),
                parents=' '.join(map(str,parents.tolist())),scope='one_per_path')
    summary,cases,clean = [],[],{}
    for seed,noise,offset in offsets(tracks.projection,len(native)):
        bias = offset.to(w)
        gates = {p:Checked(net,w,scale,params[p].to(w)) for p in POLICIES}
        logits,err = grid(net,gates,points,bias,w,radius)
        for p,gate in gates.items():
            counts,win,_ = inspect(logits.pop(p).view_as(err),err,parents)
            events,roots = switches(net,gate,dense,win,bias,w,radius)
            if noise=='none':
                clean[p] = events,win
            old,owner = clean[p]
            drift,case = compare(old,events)
            beta,alpha,multiplier = gate.theta.tolist()
            info = dict(**meta,policy=p,beta=beta,alpha=alpha,multiplier=multiplier,
                        bias_seed=seed,noise=noise,bias=digest(offset),amplitude=.01 if seed else 0.)
            hard = float(err.gather(2,win[...,None]).square().mean().sqrt())
            summary.append(dict(**info,**counts,**roots,changed=int((owner!=win).sum()),
                                hard=hard,**drift))
            if seed:
                cases.append(dict(**info,**case))
            print(p,seed,noise,len(events),drift['p95'],drift['lost'],flush=True)
    return summary,cases


def run(tag,name,data_seed,seed,mode,trial,device='cuda'):
    args = name,data_seed,seed,mode,trial
    stem = key(*args)
    folder = OUT/tag/stem
    if name!='lorenz' or folder.exists():
        raise ValueError(('Expected a fresh Lorenz run',folder))
    summary,cases = evaluate(*prepare(args),device)
    meta = dict(name=name,stem=stem,data_seed=data_seed,seed=seed,phase=mode,trial=trial)
    folder.mkdir(parents=True,exist_ok=False)
    table(folder/'cases.csv',[dict(**meta,**r) for r in cases])
    table(folder/'summary.csv',[dict(**meta,**r) for r in summary])


if __name__=='__main__':
    p = arguments()
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
