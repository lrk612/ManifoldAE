"""Paired generation at fixed expert count, starting noise and denoising clock."""
import argparse
from copy import deepcopy
from math import sqrt
from pathlib import Path

import torch

from echo_basis import OUT,NAMES,DIM,basis,fields,load,save_state,score,smooth,digest,BottleneckNet
from echo_time import Scheduled,noise,timed_weights,dispatch,refit,check_endpoint
from report import rows,table
from span_field import restore,risk_fit


def calibrated(net,early,w,x,clock,alpha,seed):
    # As in echo_time, only the noise adapter is fitted. Alpha is identical
    # in its training loss and the inference path, including the clean endpoint.
    late = deepcopy(net)
    late.autoencoder = noise.Corrected(late,noise.NoiseEncoder(64).to(x.device))
    late.switch_time = clock
    model = Scheduled(early,late,w,alpha).eval().requires_grad_(False)

    def routing(h,t,y,g):
        return timed_weights(model.alpha*dispatch(net,h,t,y,w),t)
    with torch.enable_grad():
        refit(model,net,x,seed,routing=routing)
    check_endpoint(model,net,x)
    return model


@torch.no_grad()
def run(tag,name,seed,arm,archive,device='cuda'):
    stem = f'{name}_{seed}_diffusion'
    root = OUT/'echoBasis'/stem
    updated = OUT/'spanField'/stem
    dest = OUT/tag/f'{name}_{seed}_{arm}'
    dest.mkdir(exist_ok=False,parents=True)
    raw,seq,factor,_,_ = fields(name,archive,device)
    width = raw.size(1)
    p = basis(raw)
    x = (raw.cpu()@p*sqrt(64/width)).contiguous()
    p = p.to(device)
    del raw
    ck = load(root/'diffusion'/f's{seed}'/f'{name}.pth')
    if ck['meta']['observations']!=digest(x):
        raise ValueError('Wrong pretraining observations')
    early = smooth(BottleneckNet(64),18.)
    early.load_state_dict(ck['model'])
    early.to(device)
    draws,records = [],[]
    for ref in rows(root/'scores.csv'):
        k = int(ref['k'])
        net = restore(root,ref,device)
        row, = [v for v in rows(updated/'scores.csv') if
                v['arm']==arm and v['gate']=='fitted' and int(v['k'])==k]
        if arm!='frozen':
            state = load(updated/f'{arm}_{k}.pth')
            if state['meta']['weight']!=row['weight'] or len(state['decoders'])!=k:
                raise ValueError('Wrong decoder update')
            for expert,sd in zip(net.moe.experts,state['decoders']):
                expert.decoder.load_state_dict(sd)
        w = risk_fit(net,x).to(device)
        clock,alpha = float(ref['clock']),float(row['alpha'])
        if digest(w)!=row['weight'] or digest(p)!=row['projection'] or digest(seq)!=row['trajectory']:
            raise ValueError('Wrong projection or trained gate')
        model = calibrated(net,early,w,x.to(device),clock,alpha,seed)
        meta = dict(name=name,seed=seed,k=k,d=DIM[name],arm=arm,weight=digest(w),alpha=alpha,
                    clock=clock,adapt_steps=5000)
        save_state(dest/f'k{k}.pth',dict(meta=meta,adapter=model.atlas.autoencoder.adapter.state_dict()))
        r,batch = score(name,'diffusion',seed,width,x,seq,factor,p,net,w,model)
        if max(abs(float(row[m])-r[m+'_nrmse']) for m in ('soft','hard'))>3.e-6:
            raise ValueError('Clean-time readout differs from fitted gate')
        ref_draws = rows(root/'samples.csv')
        for v in batch:
            old, = [b for b in ref_draws if int(b['k'])==k and int(b['draw'])==v['draw']
                    and b['readout']==v['readout']]
            if any(str(v[f])!=old[f] for f in ('target','initial','noise64','steps','n','n_truth')):
                raise ValueError('Sampling mismatch')
            draws.append(dict(**meta,**v))
        records.append(dict(**meta,**r))
        print(name,seed,k,arm,alpha,r['hard_nrmse'],flush=True)
    table(dest/'scores.csv',records)
    table(dest/'samples.csv',draws)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('name',choices=NAMES)
    p.add_argument('seed',type=int)
    p.add_argument('arm',choices=['frozen','collar','replay'])
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
