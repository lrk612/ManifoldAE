"""Fixed-decoder calibration on analytic controls, with independent evaluation grids."""
import argparse

import torch

import disk
import score
import transition
from encoder_fit import fit
from pilot import OUT,SHAPES,load,prepare
from core import phase2
from manifolds.evaluate import wasserstein_distance
from manifolds.run import EVAL_SEED,SAMPLES
from report import table


def run(cfg):
    name = cfg.name
    folder = OUT/cfg.tag/name
    folder.mkdir(parents=True,exist_ok=False)
    net = load(name,cfg.start,cfg.device).double().eval()
    ds,x,truth,ts,_ = prepare(name,1)
    models,updates = fit(net,x.to(cfg.device).double(),cfg.ridge)
    table(folder/'fit.csv',[r for r in updates if r['mode']=='derivative'])
    noise = torch.randn((SAMPLES,64),generator=torch.Generator().manual_seed(EVAL_SEED)).to(cfg.device)
    rows = []
    for key,model in [('original',net),('derivative',models['derivative'])]:
        model = model.cpu().double().eval()
        e = score.scan(model,name,n=128)
        seams = transition.evaluate(model,name,n=96)
        with torch.no_grad():
            cells = disk.evaluate(model,name,n=96)
        row = dict(name=name,variant=key,K=model.moe.n_experts,soft=e['soft'],hard=e['hard'],
                   worst=e['support_max'])
        for domain in ('A','U'):
            row[domain] = sum(c['pl_pass'] for c in cells if c['domain']==domain)
        for k in ('edges','overlap','both_ok','gap_max','c1_max','transition_c1_max','cycle_jac_max'):
            row[k] = seams[k]
        model = model.float().to(cfg.device)
        for hard,label in [(False,'soft_w1'),(True,'hard_w1')]:
            pred,_,_ = phase2.sample(model,ds,num_samples=SAMPLES,steps=100,initial_noise=noise,
                                     t_speciation=ts,hard=hard,save_jacobian=False)
            row[label] = wasserstein_distance(truth.numpy(),ds.project_down(pred.cpu().numpy()))
        print(row,flush=True)
        rows.append(row)
    table(folder/'transfer.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=SHAPES)
    p.add_argument('tag')
    p.add_argument('--start',default='matched12/refine0')
    p.add_argument('--device',default='cuda')
    p.add_argument('--ridge',type=float,default=1.e-5)
    torch.set_num_threads(1)
    run(p.parse_args())
