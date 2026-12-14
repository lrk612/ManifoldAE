"""Replay training checkpoints and re-mine crossings after every coordinate change."""
import math

import torch

from arc_search import collect,pack,positions
from connected_fit import inputs
from coverage_probe import checkpoint
from pilot import OUT,load
from report import table
from scale_data import training
from step_eval import arguments
from verify import encode


def gap(scores,labels):
    """Extra *relative* score needed to eject one end, even for a unique winner."""
    if scores.ndim!=3 or scores.shape[1]!=2 or scores.size(2)<2 or labels.shape!=(len(scores),):
        raise ValueError('Expected two endpoints and one source label per intersection.')
    index = labels[:,None,None].expand(-1,2,1)
    anchor = scores.gather(2,index).squeeze(2)
    rival = scores.scatter(2,index,-torch.inf).amax(2)
    return (.5+anchor-rival).amin(1)


def track_ids(runs):
    ids = torch.cat([torch.arange(len(v),device=v.device).repeat_interleave(v.size(1))+start
                     for v,start in zip(runs,offsets(runs))])
    return ids


def offsets(runs):
    start = 0
    for v in runs:
        yield start
        start += len(v)


def quantile(x,q):
    return float(torch.quantile(x,q)) if len(x) else 0.


def describe(net,packed,cache,unit,run_id):
    x,idx,data = packed
    S = torch.cat([net.moe.gate(encode(net,q)) for q in x.split(1024)])
    ordered = S.topk(2,dim=1).values
    margin = ordered[:,0]-ordered[:,1]
    active = S.amax(1,keepdim=True)-S<.5
    near = (active.sum(1)>1).sum()
    frame = dict(n=len(x),K=S.size(1),used=len(S.argmax(1).unique()),shared=int(near),
                 changes=int((S.argmax(1)[idx]!=S.argmax(1)[idx+1]).sum()),
                 median=quantile(margin,.5),p90=quantile(margin,.9))
    pairs,dist,need,source,diff = [],[],[],[],[]
    for k,(a,t) in enumerate(cache):
        if not len(a):
            continue
        a,t = a.to(x.device),t.to(x)
        p = positions(data,a,t)
        s = torch.cat([net.moe.gate(encode(net,q)) for q in p.split(1024)])
        labels = a.new_full((len(a),),k)
        g = gap(s.view(len(a),2,-1),labels)
        use = g>0
        sep = (p[::2]-p[1::2]).norm(dim=1)*unit
        i,j = run_id[idx[a]].unbind(1)
        pairs.append(a[use])
        dist.append(sep[use])
        need.append(g[use])
        source.append(labels[use])
        diff.append((i!=j)[use])

    def merge(seq,dtype):
        return torch.cat(seq) if seq else torch.empty(0,device=x.device,dtype=dtype)
    sep,move = merge(dist,x.dtype),merge(need,x.dtype)
    other = merge(diff,torch.bool)
    experts = merge(source,torch.long)
    rows = dict(frame,active=len(sep),owned=int((move>=.5).sum()),locked=int((move>3.).sum()),
                far=int((sep>.1).sum()),above=int((sep>.01).sum()),cross=int(other.sum()),
                sep50=quantile(sep,.5),sep90=quantile(sep,.9),worst=quantile(sep,1.),
                gap50=quantile(move,.5),gap90=quantile(move,.9),
                top=int(torch.bincount(experts,minlength=S.size(1)).max()))
    if len(pairs):
        edges = torch.cat(pairs)
        rows['edges'] = len(edges.unique())
        rows['runs'] = len(run_id[idx[edges]].unique())
    else:
        rows.update(edges=0,runs=0)
    return rows


def audit(net,x,runs,scale,parts=4,buffer=.5):
    data = pack(runs)
    unit = scale/math.sqrt(x.size(1))
    cache,charts = collect(net,x,data,unit,parts,buffer)
    summary = describe(net,data,cache,unit,track_ids(runs))
    if summary['active']!=sum(r['inside'] for r in charts):
        raise ArithmeticError('Inconsistent membership.')
    return summary,charts


def progression(cfg,net):
    group = cfg.start.split('/')[1]
    if cfg.name=='ks':
        for step in ('geo','refined'):
            state = checkpoint(OUT/'pde_transfer'/'matched'/f'ks_{step}.pth')
            net.load_state_dict(state['model'])
            yield step,net
    else:
        if group=='3':
            yield 'geo',load(cfg.name,'flow8',cfg.device)
        initial = {'1':'split1008/local','3':'flow8R'}[group]
        yield 'refined',load(cfg.name,initial,cfg.device)
        yield 'risk',load(cfg.name,f'risk{group}/r0',cfg.device)
    for tag,path in [('joint',f'jointE/{group}/n8'),('grow',f'fitF/{group}/grow'),
                     ('final',f'combinedG/{group}/clean')]:
        state = checkpoint(OUT/path/f'{cfg.name}.pth')
        net.load_state_dict(state['model'])
        yield tag,net


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    net,_,x,scale,_,ds = inputs(cfg)
    runs = [v.to(x.device,torch.float64) for v in training(cfg,x,tracks_only=True)]
    summaries,charts = [],[]
    for tag,model in progression(cfg,net):
        print(tag,flush=True)
        row,detail = audit(model.double().eval(),x.double(),runs,scale)
        print(tag,row,flush=True)
        summaries.append(dict(tag=tag,**row))
        charts.extend(dict(tag=tag,**r) for r in detail)
    table(dest/'history.csv',summaries)
    table(dest/'charts.csv',charts)


if __name__=='__main__':
    run(arguments())
