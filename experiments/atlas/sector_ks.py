"""Apply the same fixed-gate objectives to the native KS fields."""
import argparse
from copy import deepcopy
from pathlib import Path
import torch

from join_collision import scan
from join_ks import inputs,models,dataset
from join_ks_eval import evaluate,fields
from join_sample import install,refit
from join_train import fit
from pilot import OUT,save_state
from report import table
from sector_train import build,DOMAIN,ARMS
from chord_train import AIM,PENALTIES,regularizer


def run(tag,data,seed,mode,device,arms):
    folder = OUT/tag/mode/f's{seed}'
    folder.mkdir(parents=True,exist_ok=False)
    x = inputs(data)[0].to(device).contiguous()
    base = next(m for m in models('joinKS',data,seed,mode,device,extra='joinKSExtra') if m[0]=='start')
    _,start,denoiser,clock,center,scale = base
    runs = [base]
    training = []
    for arm in arms:
        clean = deepcopy(start)
        guard = []
        objective = 'joint' if arm in DOMAIN else 'difference'
        if arm in PENALTIES+AIM:
            info = fit(clean,x,seed,objective,edge_loss=regularizer(arm))
        else:
            info = fit(clean,x,seed,objective,extra=build(arm,guard))
        if arm in DOMAIN:
            g = guard[0]
            info.update(observed=g.observed,rim=g.rim,fallback=g.fallback)
        training.append(dict(seed=seed,mode=mode,arm=arm,base=objective,**info))
        save_state(folder/f'{arm}.pth',dict(model=clean.state_dict()))
        net = deepcopy(denoiser)
        if net is not None:
            install(net,clean)
        runs.append((arm,clean,net,clock,center,scale))
        if net is not None and arm in ('signed','rim',*PENALTIES,*AIM):
            tuned = deepcopy(net)
            refit(tuned,clean,x,seed)
            save_state(folder/f'{arm}_adapter.pth',dict(adapter=tuned.atlas.autoencoder.adapter.state_dict()))
            runs.append((arm+'_cal',clean,tuned,clock,center,scale))
    table(folder/'training.csv',training)
    evaluate(tag,'joinKS',seed,mode,data,device,suite=([r[0] for r in runs],runs))
    # Double precision trajectory intersection search after generation.
    seq,_,_,factor = fields(dataset(data),center.cpu(),scale.cpu())
    atlas = [(a,m) for a,m,*_ in runs if not a.endswith('_cal')]
    checks = [dict(seed=seed,mode=mode,**r) for r in scan(atlas,seq.unsqueeze(0).double(),factor/8)]
    table(folder/'contacts.csv',checks)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--mode',choices=('clean','diffusion'),required=True)
    p.add_argument('--arms',nargs='+',choices=ARMS+PENALTIES+AIM,required=True)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
