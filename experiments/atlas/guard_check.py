"""Verify fixed-domain updates on training pairs, held-out switches and generation."""
import argparse
import copy
from pathlib import Path

import torch

from pilot import OUT, ROOT
from coverage_probe import checkpoint
from connected_fit import inputs, scoring
from flow_test import heldout, run as flow
from joint_eval import evaluate
from admission import audit
from transition_check import transition_check
from pde_transfer import even
from pde.evaluate import sample, generation_distance, SAMPLES
from report import table


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    if any((dest/f'{key}.csv').exists() for key in ('charts','tests','samples')):
        raise FileExistsError('Use a new evaluation directory.')
    source,_,x,scale,ts,ds = inputs(cfg)
    models = {'start':source}
    for mode in cfg.modes:
        model = copy.deepcopy(source)
        ck = checkpoint(dest/mode/f'{cfg.name}.pth')
        if ck['guard']['start']!=cfg.start or ck['guard']['mode']!=mode:
            raise ValueError('Mismatched guard checkpoint.')
        model.load_state_dict(ck['model'])
        for key,value in source.state_dict().items():
            if not key.startswith(('moe.experts.','autoencoder.decoder.')):
                if not torch.equal(value,model.state_dict()[key]):
                    raise ValueError(f'Changed encoder or gate at {key}.')
        models[mode] = model
    variants = scoring(models,x) if cfg.bounded else models
    header = dict(name=cfg.name,K=source.moe.n_experts,start=cfg.start)
    charts = []
    for key,net in variants.items():
        values = audit(copy.deepcopy(net).cpu().double(),x.cpu().double(),2)
        charts.extend(dict(**header,tag=key,**r) for r in values)
        print(key,'admitted',sum(r['accepted'] for r in values),len(values),flush=True)
    table(dest/'charts.csv',charts)
    tests = []
    for seed in ([None] if cfg.name=='ks' else [None,20261214,20261215]):
        tracks = ds if cfg.name=='ks' else heldout(ds,seed).to(cfg.device)
        rows = evaluate(cfg.name,variants,tracks,scale,x,2)
        for row in rows:
            net = variants[row['tag']]
            metrics = transition_check(net,tracks,scale)
            if metrics.pop('switch_count')!=row['switches']:
                raise ValueError('Inconsistent switch set.')
            tests.append(dict(split=seed or 'standard',start=cfg.start,**row,**metrics))
            print(seed,row['tag'],row['actual_bad'],metrics['gap_max'],metrics['transition_c1_p95'],flush=True)
    table(dest/'tests.csv',tests)
    if not cfg.sample:
        return
    # Sample with the learned gate. Clean-time bounded scores are diagnostic only.
    output = dest/'samples.csv'
    if cfg.name=='lorenz':
        flow([cfg.start]+[f'{cfg.tag}/{k}' for k in cfg.modes],cfg.device,output)
        return
    truth = even(even(ds.flatten(0,1),1000),SAMPLES)
    noise = torch.randn(truth.shape,generator=torch.Generator().manual_seed(20261129)).to(cfg.device)
    rows = []
    for tag,model in models.items():
        row = dict(tag=tag)
        for key,hard in [('soft_w1',False),('hard_w1',True)]:
            pred,_ = sample(model,noise,ts,hard)
            row[key] = generation_distance(truth,pred)*scale
        rows.append(row)
    table(output,rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=('ks','lorenz'))
    p.add_argument('tag')
    p.add_argument('start')
    p.add_argument('--modes',nargs='+',default=['mean','focus','bridge'])
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    p.add_argument('--bounded',action='store_true')
    p.add_argument('--sample',action='store_true')
    torch.set_num_threads(1)
    run(p.parse_args())
