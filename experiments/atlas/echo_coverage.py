"""Measure candidate support on the original ordered test fields. No model updates."""
import argparse
from math import sqrt
from pathlib import Path

import torch

from echo_basis import OUT,DIM,NAMES,basis,fields,load,fit,digest,dispatch,smooth,MoE_BottleneckNet
from report import rows,table
from sector_split_eval import band


def support(scores,err):
    """A safe switch needs the same two eligible charts on both observed endpoints."""
    if scores.shape!=err.shape or not torch.isfinite(err).all() or not torch.isfinite(scores).all():
        raise ValueError('Incompatible scores and errors')
    chosen = scores.argmax(1)
    candidate = band(scores)
    ok = err<=.05
    valid = candidate&ok
    i = torch.where(chosen[1:]!=chosen[:-1])[0]
    u,v = chosen[i],chosen[i+1]
    possible = candidate[i,v]&candidate[i+1,u]
    worst = torch.stack([err[j,k] for j in (i,i+1) for k in (u,v)]).amax(0)
    passed = worst<=.05
    return dict(frames=len(err),covered=int(valid.any(1).sum()),overlap=int((candidate.sum(1)>1).sum()),
                double_ok=int((valid.sum(1)>1).sum()),unavailable=int((~ok.any(1)).sum()),
                failed=int((~ok.gather(1,chosen[:,None])).sum()),switches=len(i),
                both_ok=int(passed.sum()),inside=int(possible.sum()),safe=int((possible&passed).sum()),
                worst_error=float(worst.max()) if len(i) else None,
                worst_left=int(i[worst.argmax()]) if len(i) else None)


@torch.no_grad()
def run(tag,name,archive,device):
    dest = OUT/tag/name/'scores.csv'
    if dest.exists():
        raise FileExistsError(dest)
    raw,seq,factor,_,_ = fields(name,archive,device)
    p = basis(raw)
    c = sqrt(64/seq.size(1))
    x = (raw.cpu()@p*c).contiguous()
    del raw
    p = p.to(device)
    targets = digest(seq)
    records = []
    for folder in sorted((OUT/'echoBasis').glob(name+'_*')):
        if not folder.is_dir():
            continue
        for ref in rows(folder/'scores.csv'):
            k = int(ref['k'])
            state = load(folder/f'k{k}'/'atlas.pth')
            net = MoE_BottleneckNet(64,intrinsic_dim=DIM[name],n_experts=k)
            smooth(net.autoencoder,18.)
            smooth(net.moe,6.)
            net.load_state_dict(state['model'])
            net.eval().requires_grad_(False)
            w = fit(net.double(),x.double())[0].float().to(device)
            ids = dict(trajectory=targets,observations=digest(x),projection=digest(p),weight=digest(w))
            if state['seed']!=int(ref['seed']) or any(ref[f]!=v for f,v in ids.items()):
                raise ValueError(f'Unpaired replay {folder} {k}')
            net.float().to(device)
            t = seq.new_full((len(seq),1),.99)
            h = net.autoencoder.encode(.99*(seq@p*c),t)
            features = torch.stack([a(h)[0] for a in net.moe.experts],1)
            y = net.autoencoder.decode(features.flatten(0,1)).unflatten(0,features.shape[:2])
            s = dispatch(net,h,t,y,w)
            err = ((y@p.T)/c-seq[:,None]).square().mean(-1).sqrt()*factor
            scores = support(s,err)
            for f in ('frames','switches','both_ok','unavailable','failed'):
                if int(ref[f] or 0)!=scores[f]:
                    raise ValueError(f'Different {f} for {folder} {k}')
            records.append(dict(name=name,seed=ref['seed'],phase=ref['phase'],k=k,**ids,**scores))
    if len(records)!=12:
        raise ValueError('Incomplete field models')
    dest.parent.mkdir(parents=True,exist_ok=True)
    table(dest,records)


def collect(root,out):
    from basin_report import check
    def key(r):
        return tuple(r[k] for k in ('name','seed','phase','k'))
    data = [r for name in NAMES for r in rows(root/'echoCoverage'/name/'scores.csv')]
    items = {key(r):r for r in data}
    check(len(data)==len(items)==len(out['basis'])==48,'Incomplete coverage')
    for ref in out['basis']:
        row = items[key(ref)]
        check(all(row[f]==ref[f] for f in ('weight','observations','projection','trajectory','switches',
              'frames','failed','unavailable')) and int(row['both_ok'])==int(ref['both_ok'] or 0),key(ref))
        n,both,inside,safe,count = [int(row[f]) for f in ('frames','both_ok','inside','safe','switches')]
        check(0<=safe<=min(both,inside)<=max(both,inside)<=count<n and safe>=both+inside-count
              and 0<=int(row['double_ok'])<=int(row['overlap'])<=n
              and n-int(row['failed'])<=int(row['covered'])<=n-int(row['unavailable']),key(ref))
        if count:
            check(0<=int(row['worst_left'])<n-1 and
                  abs(float(row['worst_error'])-float(ref['worst_error']))<1.e-6,key(ref))
        out['coverage'].append(row)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('name',choices=NAMES)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
