"""Field transfer with paired decoder updates and a training-only gate calibration."""
import argparse
from math import sqrt
from pathlib import Path

import torch

from bridge_path import inspect
from echo_basis import OUT,DIM,NAMES,fields,load,basis,smooth,digest,MoE_BottleneckNet,even,save_state
from echo_coverage import support
from echo_time import timed_weights
from report import rows,table
from sector_split_eval import band
from span_fit import graph,collar,calibrate,predict,adapt,risk_fit,residual,error


ARMS = ('frozen','replay','collar')


def data(name,archive,device):
    raw,seq,factor,_,_ = fields(name,archive,device)
    p = basis(raw)
    c = sqrt(64/raw.shape[1])
    x = (raw.cpu()@p*c).contiguous()
    p = p.to(device)
    train_error = residual(raw,p)
    test_error = residual(seq,p)*factor
    ids = dict(trajectory=digest(seq),observations=digest(x),projection=digest(p))
    return x.to(device),train_error,(seq@p)*c,test_error,factor,ids


def restore(folder,ref,device):
    state = load(folder/f"k{ref['k']}"/'atlas.pth')
    net = MoE_BottleneckNet(64,intrinsic_dim=DIM[ref['name']],n_experts=int(ref['k']))
    smooth(net.autoencoder,18.)
    smooth(net.moe,6.)
    net.load_state_dict(state['model'])
    if int(ref['seed'])!=state['seed']:
        raise ValueError('Wrong pretraining seed')
    return net.eval().requires_grad_(False).to(device)


def nrmse(pred,x,extra,factor):
    err = (pred-x).square().mean(1)*factor**2+extra.square()
    return float(even(err,1000).mean().sqrt())


@torch.no_grad()
def evaluate(net,w,alpha,x,extra,factor):
    logits,y = predict(net,x,w)
    native = error(y,x,extra/factor)*factor
    s = logits*alpha
    weights = timed_weights(s,x.new_full((len(x),1),.99))
    hard = y[torch.arange(len(x),device=x.device),s.argmax(1)]
    soft = (weights[:,:,None]*y).sum(1)
    r = support(s,native)
    r.update(hard=nrmse(hard,x,extra,factor),soft=nrmse(soft,x,extra,factor),
             worst_owner=float(native.gather(1,s.argmax(1,keepdim=True)).max()),
             owner=digest(s.argmax(1)),candidates=digest(band(s)))
    return r,s,native


def path_checks(net,w,alpha,x,extra,factor):
    # Re-evaluate the complete test trajectory in double precision for root finding.
    model,weight = net.cpu().double(),w.cpu().double()
    def fn(obs):
        logits,y = predict(model,obs,weight)
        return logits*alpha,y
    return inspect(x.cpu().double(),fn,factor,extra.cpu().double())


@torch.no_grad()
def run(tag,name,seed,phase,archive,device='cuda'):
    stem = f'{name}_{seed}_{phase}'
    folder = OUT/'echoBasis'/stem
    dest = OUT/tag/stem
    dest.mkdir(exist_ok=False,parents=True)
    x,tr,seq,extra,factor,ids = data(name,archive,device)
    adj = graph(x)
    results,paths,edges = [],[],[]
    for ref in rows(folder/'scores.csv'):
        if any(ref[k]!=v for k,v in ids.items()) or ref['phase']!=phase:
            raise ValueError('Different field observations')
        k = int(ref['k'])
        origin = restore(folder,ref,device)
        w0 = risk_fit(origin,x)
        if digest(w0)!=ref['weight']:
            raise ValueError('Different cycle metric')
        s,_ = predict(origin,x,w0)
        prior = band(s)
        target = collar(x,s,adj)
        for arm in ARMS:
            active = target if arm=='collar' else prior
            net = origin if arm=='frozen' else adapt(origin,x,active,seed)
            w = w0 if arm=='frozen' else risk_fit(net,x)
            scores,y = predict(net,x,w)
            ok = error(y,x,tr)<=.05
            a = calibrate(scores,ok,target)
            meta = dict(name=name,seed=seed,phase=phase,k=k,arm=arm,**ids,weight=digest(w),
                        pairs=int(active.sum()),target=int(target.sum()),source=int(prior.sum()),
                        target_bad=int((~ok&target).sum()),steps=0 if arm=='frozen' else 3000)
            if arm!='frozen':
                save_state(dest/f'{arm}_{k}.pth',dict(
                    decoders=[m.decoder.state_dict() for m in net.moe.experts],meta=meta))
            for label,alpha in [('original',1.),('fitted',a)]:
                row,logits,err = evaluate(net,w,alpha,seq,extra,factor)
                fixed = dict(**meta,gate=label,alpha=alpha)
                if label=='original':
                    control = row
                    if arm=='frozen':
                        if any(int(ref[key] or 0)!=row[key] for key in ('switches','failed','both_ok')):
                            raise ValueError(f'Unpaired endpoints {stem} K{k}')
                        if max(abs(row[m]-float(ref[m+'_nrmse'])) for m in ('soft','hard'))>3.e-6:
                            raise ValueError('Changed reference reconstruction')
                if row['owner']!=control['owner']:
                    raise ValueError('Gate calibration changed an owner')
                results.append(dict(**fixed,**row))
                # Inspect both widths for the existing and expanded experts.
                if arm!='replay':
                    info,records = path_checks(net,w,alpha,seq,extra,factor)
                    net.float().to(device)
                    paths.append(dict(**fixed,**info))
                    edges.extend(dict(**fixed,**r) for r in records)
            print(name,seed,phase,k,arm,meta['target_bad'],round(a,5),row['both_ok'],row['safe'],row['switches'],flush=True)
    for file,g in [('scores',results),('path',paths),('edges',edges)]:
        if g:
            table(dest/(file+'.csv'),g)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('name',choices=NAMES)
    p.add_argument('seed',type=int)
    p.add_argument('phase',choices=['clean','diffusion'])
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    return p


if __name__=='__main__':
    torch.set_num_threads(1)
    run(**vars(arguments().parse_args()))
