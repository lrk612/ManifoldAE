"""Replay every Lorenz root before and after a positive rescaling of the gate."""
from copy import deepcopy

import torch

from basin_fit import arguments,key
from report import rows,table
from slope_dense import Dense,brackets,cached
from span_flow import OUT,digest,lineage,ties
from weave_fit import prepare
from weave_flow import TEST,Checked,grids,root_hash


PAIRS = (('relative','wide'),('graph','full'))


def compare(left,right):
    """Match by the actual path and bracket, never by a nearest time heuristic."""
    def lookup(data):
        ids,records = data
        entries = {(v['path'],v['lo16'],v['hi16']):(i,v)
                   for i in ids.tolist() for v in [records[i]]}
        if len(entries)!=len(ids):
            raise ValueError('Duplicate physical bracket')
        return entries
    a,b = map(lookup,(left,right))
    common = sorted(a.keys() & b.keys())
    if not common:
        raise ValueError('No shared brackets')
    index = direction = third = changed = 0
    delta = []
    for k in common:
        i,r = a[k]
        j,s = b[k]
        index += int(i!=j)
        direction += int((r['src'],r['dst'])!=(s['src'],s['dst']))
        third += int(r['third']!=s['third'])
        diff = abs(r['frame']-s['frame'])
        changed += int(diff>0)
        delta.append(diff)
    peak = max(delta)
    k = common[delta.index(peak)]
    i,r = a[k]
    j,s = b[k]
    return dict(before=len(a),after=len(b),paired=len(common),missing=len(a)-len(common),
                extra=len(b)-len(common),id_errors=index,direction_errors=direction,
                third_errors=third,frame_changed=changed,frame_max=peak,time_max=.01*peak,
                id=i,other_id=j,path=k[0],lo16=k[1],hi16=k[2],src=r['src'],dst=r['dst'],
                third=r['third'],frame=r['frame'],other_frame=s['frame'])


@torch.no_grad()
def replay(ds,net,w,scale,radius,params,reference,device):
    model = deepcopy(net).to(device=device,dtype=torch.double).eval().requires_grad_(False)
    w,scale = [torch.as_tensor(x,dtype=torch.double,device=device) for x in (w,scale)]
    tracks,native,states = cached(ds,TEST)
    solution = Dense(tracks,device)
    parents = lineage(model.moe.gate,len(model.moe.experts)).to(device)
    gates = {p:Checked(model,w,scale,params[p].to(w)) for pair in PAIRS for p in pair}
    data,err = grids(model,gates,tracks,native,w,float(radius))
    meta = dict(test_seed=TEST,trajectory=digest(tracks.original),states=states,
                observations=digest(ds.high),weight=digest(w))
    events,hashes = {},{}
    for p,gate in gates.items():
        scores,old,_ = data.pop(p)
        win = scores.view_as(err).argmax(2)
        items,layers,_ = brackets(win.cpu())
        records = ties(model,solution,gate,parents,float(radius),items.to(device))
        checks = gate.audit(win.numel()+len(old),len(records))
        for grid,(ids,_) in layers.items():
            ref = reference[p,grid]
            if (any(str(ref[k])!=str(v) for k,v in meta.items()) or
                    any(int(ref[k])!=checks[k] for k in ('gate_checked','root_checked')) or
                    [float(ref[k]) for k in ('beta','alpha','multiplier')]!=gate.theta.tolist() or
                    int(ref['switches'])!=len(ids)):
                raise ValueError(('Different test run',p,grid))
            events[p,grid] = ids,records
            hashes[p,grid] = root_hash(records,ids)
    results = []
    for p,q in PAIRS:
        for grid in (1,16):
            left,right = hashes[p,grid],hashes[q,grid]
            a,b = reference[p,grid],reference[q,grid]
            results.append(dict(**meta,policy=p,scaled=q,grid=grid,multiplier=b['multiplier'],
                                root_hash=left,scaled_hash=right,same_hash=int(left==right),
                                reproduced=int(left==a['root_hash']),
                                scaled_reproduced=int(right==b['root_hash']),
                                **compare(events[p,grid],events[q,grid])))
    return results


def run(tag,name,data_seed,seed,mode,trial,device='cuda'):
    args = name,data_seed,seed,mode,trial
    stem = key(*args)
    dest = OUT/tag/stem
    if name!='lorenz' or dest.exists():
        raise ValueError(('Expected a new Lorenz evaluation',dest))
    ref = {(r['policy'],int(r['grid'])):r for r in rows(OUT/'weaveFlow'/stem/'summary.csv')}
    records = replay(*prepare(args),ref,device)
    meta = dict(stem=stem,name=name,data_seed=data_seed,seed=seed,phase=mode,trial=trial)
    dest.mkdir(parents=True,exist_ok=False)
    table(dest/'roots.csv',[dict(**meta,**r) for r in records])


if __name__=='__main__':
    parser = arguments()
    parser.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
