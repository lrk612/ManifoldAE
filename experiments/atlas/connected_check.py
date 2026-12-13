"""Audit connected training targets, learned domains and held-out trajectories separately."""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from scipy.sparse.csgraph import connected_components

from pilot import OUT, ROOT
from prior import graph
from verify import encode
from report import table
from coverage_probe import checkpoint
from connected_fit import targets, inputs, scoring
from component_bound import bound, check_ks
from path_audit import audit
from flow_test import heldout, run as sample_flow
from pde_transfer import even
from pde.evaluate import SAMPLES, sample, generation_distance
from joint_eval import evaluate


@torch.no_grad()
def run(cfg):
    folder = OUT/cfg.tag
    files = [folder/f'{key}.csv' for key in ('paths','feasible','labels','fresh')]
    if any(p.exists() for p in files):
        raise FileExistsError('Audit already started in this folder.')
    net,_,x,scale,ts,ds = inputs(cfg)
    models,options = {'base':net},{}
    for p in sorted(folder.glob(f'*/{cfg.name}.pth')):
        ck = checkpoint(p)
        args = ck['connected']
        if args['start']!=cfg.start or args['mode']!=p.parent.name or args['degree']!=8:
            raise ValueError('Check the starting model, degree and run directory.')
        alt = copy.deepcopy(net)
        alt.load_state_dict(ck['model'])
        if any(not torch.equal(u,v) for u,v in zip(net.autoencoder.parameters(),alt.autoencoder.parameters())):
            raise ValueError('Changed backbone.')
        options[p.parent.name] = args
        models[p.parent.name] = alt
    if not options:
        raise ValueError('No completed fits found.')
    variants = scoring(models,x)
    data = x.cpu().numpy()
    degrees = (4,8,16,32,64)
    graphs = {k:graph(data,k)[0] for k in degrees}
    paths,feasible,labels = [],[],[]
    h = encode(net,x)
    scores = {}
    for tag,alt in variants.items():
        scores[tag] = torch.cat([alt.moe.gate(chunk) for chunk in h.split(512)]).cpu().numpy()
        ks = degrees if tag in ('base','base_bounded') else (8,32)
        desc = dict(name=cfg.name,K=net.moe.n_experts,tag=tag)
        paths.extend(dict(**desc,**r) for r in audit(data,scores[tag],degrees=ks))
        if tag.endswith('_bounded'):
            continue
        err = torch.stack([(alt.autoencoder.decode(a(h)[0])-x).square().mean(1).sqrt()
                           for a in alt.moe.experts],1).cpu().numpy()*scale
        for k in ks:
            check = check_ks if cfg.name=='ks' and tag=='base' else bound
            feasible.append(dict(**desc,degree=k,**check(graphs[k],err)))
    for tag,args in options.items():
        adj = graphs[8]
        target = targets(data,adj,scores['base_bounded'],tag,args['seed'])
        total = sum(connected_components(adj[target==k][:,target==k],return_labels=False)
                    for k in range(net.moe.n_experts))
        for label in (tag,tag+'_bounded'):
            pred = scores[label].argmax(1)
            labels.append(dict(name=cfg.name,K=net.moe.n_experts,tag=label,
                changed=int((target!=scores['base_bounded'].argmax(1)).sum()),
                target_pieces=total,mismatched=int((target!=pred).sum())))
    for p,records in zip(files,(paths,feasible,labels)):
        table(p,records)
    if cfg.name=='lorenz':
        tracks = heldout(ds,20261214).to(cfg.device)
        data = evaluate(cfg.name,variants,tracks,scale,x,2)
        table(files[-1],[dict(holdout_seed=20261214,**r) for r in data])
    if not cfg.sample:
        return
    dest = folder/'samples.csv'
    if dest.exists():
        raise FileExistsError(dest)
    if cfg.name=='lorenz':
        sample_flow([cfg.start]+[f'{cfg.tag}/{k}' for k in options],cfg.device,dest)
        return
    truth = even(even(ds.flatten(0,1),1000),SAMPLES)
    noise = torch.randn(truth.shape,generator=torch.Generator().manual_seed(20261129)).to(cfg.device)
    rows = []
    for tag,model in models.items():
        row = dict(tag=tag)
        for key,hard in [('soft_w1',False),('hard_w1',True)]:
            prediction,_ = sample(model,noise,ts,hard)
            row[key] = generation_distance(truth,prediction)*scale
        rows.append(row)
    table(dest,rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=('ks','lorenz'))
    p.add_argument('tag')
    p.add_argument('start')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    p.add_argument('--sample',action='store_true')
    torch.set_num_threads(1)
    run(p.parse_args())
