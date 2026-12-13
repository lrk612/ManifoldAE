"""Measure geometric transfer of a learned cycle metric to the analytic controls."""
import argparse

import torch

from pilot import OUT,SHAPES,load,prepare
import disk
import score
import transition
from cycle_metric import variants
from cycle_metric_eval import explicit
from report import table
from core import phase2
from manifolds.evaluate import wasserstein_distance
from manifolds.run import EVAL_SEED,SAMPLES


def run(cfg):
    folder = OUT/cfg.tag/cfg.name
    folder.mkdir(parents=True,exist_ok=False)
    name = cfg.name
    original = load(name,cfg.start,cfg.device).eval().requires_grad_(False)
    ds,x,truth,ts,_ = prepare(name,1)
    models = variants(original,x.to(cfg.device))
    noise = torch.randn((SAMPLES,64),generator=torch.Generator().manual_seed(EVAL_SEED)).to(cfg.device)
    rows = []
    for key,net in models.items():
        diff = explicit(net,x[:128].to(cfg.device),ts) if key!='base' else None
        net = net.cpu().double().eval()
        e = score.scan(net,name,n=128)
        seam = transition.evaluate(net,name,n=96)
        with torch.no_grad():
            cells = disk.evaluate(net,name,n=96)
        row = dict(name=name,tag=key,K=net.moe.n_experts,soft=e['soft'],hard=e['hard'],
                   worst=e['support_max'],soft_check=diff)
        for domain in ('A','U'):
            row[domain] = sum(c['pl_pass'] for c in cells if c['domain']==domain)
        for k in ('edges','overlap','both_ok','gap_max','c1_max','transition_c1_max','cycle_jac_max'):
            row[k] = seam[k]
        net = net.float().to(cfg.device)
        for hard,label in [(False,'soft_w1'),(True,'hard_w1')]:
            pred,_,_ = phase2.sample(net,ds,num_samples=SAMPLES,steps=100,initial_noise=noise,
                                     t_speciation=ts,hard=hard,save_jacobian=False)
            row[label] = wasserstein_distance(truth.numpy(),ds.project_down(pred.cpu().numpy()))
        print(row,flush=True)
        rows.append(row)
    table(folder/'mesh.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=SHAPES)
    p.add_argument('tag')
    p.add_argument('--start',default='matched12/refine0')
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(p.parse_args())
