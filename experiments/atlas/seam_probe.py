"""Audit two-expert residuals at temporal switches with the original evaluation scale."""
import argparse
from pathlib import Path

import torch

from pilot import OUT,ROOT,load,prepare
from flow_test import heldout
from coverage_probe import fields,checkpoint
from chord_check import splits
from seam_residual import residuals
from verify import encode
from report import table


@torch.no_grad()
def evaluate(net,tracks,scale):
    runs = []
    for i,x in enumerate(tracks):
        owner,preds = [],[]
        for v in x.split(64):
            h = encode(net,v)
            z,g = net.moe.expert_outputs(h)
            owner.append(g.argmax(1))
            preds.append(net.autoencoder.decode(z.flatten(0,1)).unflatten(0,g.shape))
        runs.extend(dict(track=i,**r) for r in residuals(torch.cat(owner),x,torch.cat(preds),scale))
    return runs


def summary(rows):
    if not rows:
        return dict(switches=0)
    def total(k):
        return sum(r[k] for r in rows)
    bad = len(rows)-total('both_ok')
    return dict(switches=len(rows),fail=bad,common_fail=total('common_fail'),
                convex_fail=total('convex_fail'),common_share=total('common_sq')/total('total_sq')
                if total('total_sq') else None,
                **{k:max(r[k] for r in rows) for k in ('gap_max','worst_error','common_max','convex_max')})


def run(cfg):
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=True,parents=True)
    dest = folder/(cfg.name+'.csv')
    if dest.exists():
        raise FileExistsError(dest)
    entries = []
    def record(tag,net,x,scale):
        row = dict(name=cfg.name,tag=tag,K=net.moe.n_experts,n=x.shape[0]*x.shape[1])
        stats = evaluate(net.eval(),x,scale)
        print(row,summary(stats),flush=True)
        entries.append(dict(**row,**summary(stats)))

    if cfg.name=='lorenz':
        data,train,*_ = prepare(cfg.name,1)
        x = heldout(data,cfg.seed).to(cfg.device)
        scale = 1./(train-train.mean(0)).square().mean().sqrt().item()
        for i in (3,0,1,2):
            for base in ('combinedG','footH'):
                tag = f'{base}/{i}/clean'
                record(tag,load(cfg.name,tag,cfg.device),x,scale)
    else:
        x,scale,models = fields(cfg.name,cfg,('v7','matched'))
        net = models['matched'].to(cfg.device)
        for tag,model in models.items():
            record(tag,model.to(cfg.device),x,scale)
        if cfg.name=='lo':
            for seed in (1,2,3):
                for mode in ('control','expand'):
                    tag = f'pairI/{mode}{seed}'
                    net.load_state_dict(checkpoint(OUT/tag/'lo.pth')['model'])
                    record(tag,net,x,scale)
        if cfg.name=='ks':
            cfg.bursts = True
            burst = next(splits(cfg,x))[1]
            for tag in ('combinedG/ks/clean','footH/ks/clean','encodeI/ks/derivative'):
                net.load_state_dict(checkpoint(OUT/tag/'ks.pth')['model'])
                record(tag,net,x,scale)
                record(tag+'/bursts',net,burst,scale)
    table(dest,entries)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=['lo','cylinder','ks','lorenz'])
    p.add_argument('tag')
    p.add_argument('--seed',type=int,default=20261218)
    p.add_argument('--device',default='cuda')
    p.add_argument('--source',type=Path,default=ROOT)
    torch.set_num_threads(1)
    run(p.parse_args())
