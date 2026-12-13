"""Use known geometry only after the update is fixed by training observations."""
import argparse
import copy

import torch

from pilot import OUT,SHAPES,load,prepare
import disk
import score
import transition
from chart_step import variants
from core import phase2
from manifolds.evaluate import wasserstein_distance
from manifolds.run import EVAL_SEED,SAMPLES
from report import table
from step_eval import explicit
from step_probe import distinct,probe
from topology import _mesh,ManifoldDataset


def run(name,tag,device,seed,builder=variants):
    dest = OUT/tag/name
    dest.mkdir(parents=True,exist_ok=False)
    start = 'matched12/refine0' if seed==1 else f'cross{seed}'
    original = load(name,start,device).eval().requires_grad_(False)
    ds,x,truth,ts,_ = prepare(name,seed)
    if seed!=1:
        if original.data_seed!=seed:
            raise ValueError('Mismatched held-out projection.')
        ts = original.switch_time
    x = x.to(device)
    models,log = builder(original,x)
    table(dest/'strength.csv',log)
    raw,basis = _mesh(name,16384 if name=='circle' else 128)[:2]
    pr = torch.as_tensor(ManifoldDataset(name,high_dim=64,seed=seed).projection_matrix,
                         device=device,dtype=torch.double)
    pts = torch.as_tensor(raw,device=device)@pr.T
    b = torch.linalg.qr(pr@torch.as_tensor(basis,device=device),mode='reduced').Q
    rng = torch.Generator().manual_seed(EVAL_SEED+(seed if seed!=1 else 0))
    noise = torch.randn((SAMPLES,64),generator=rng).to(device)
    result = {}
    rows = []
    for key,net,source in distinct(models,reuse=builder is variants):
        if key==source:
            diff = explicit(net,x[:128],ts)
            work = copy.deepcopy(net).cpu().double().eval()
            clean = score.scan(work,name,n=128,seed=seed)
            seam = transition.evaluate(work,name,n=96,seed=seed)
            with torch.no_grad():
                cells = disk.evaluate(work,name,n=96,seed=seed)
            row = dict(name=name,K=net.moe.n_experts,soft=clean['soft'],hard=clean['hard'],
                       worst=clean['support_max'],noisy_check=diff)
            for kind in ('A','U'):
                row[kind] = sum(c['pl_pass'] for c in cells if c['domain']==kind)
            for k in ('edges','overlap','both_ok','gap_max','c1_max','transition_c1_max','cycle_jac_max'):
                row[k] = seam[k]
            for hard,label in [(False,'soft_w1'),(True,'hard_w1')]:
                pred,_,_ = phase2.sample(net,ds,num_samples=SAMPLES,steps=100,initial_noise=noise,
                                         t_speciation=ts,hard=hard,save_jacobian=False)
                row[label] = wasserstein_distance(truth.numpy(),ds.project_down(pred.cpu().numpy()))
            stats = probe(net,pts,b)
            stats['overlap_sites'] = stats.pop('overlap')
            result[key] = dict(**row,**stats)
        rows.append(dict(tag=key,**result[source]))
        print(name,key,rows[-1],flush=True)
    table(dest/'mesh.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('names',nargs='+',choices=SHAPES)
    p.add_argument('--device',default='cuda')
    p.add_argument('--seed',type=int,default=1)
    cfg = p.parse_args()
    torch.set_num_threads(1)
    for name in cfg.names:
        run(name,cfg.tag,cfg.device,cfg.seed)
