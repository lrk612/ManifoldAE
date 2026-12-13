"""Paired v7 and atlas comparison with independent projections and Phase 1 seeds.

Run manifolds.run for both stages first, using --log-root experiments/atlas/out/general/log.
The two methods use the same backbone and identical new Gaussian sampling noise.
"""
import argparse
import csv
from pathlib import Path

import torch
import numpy as np

import disk
import generate
import learn
import noise
import refine
import score
import transition
from pilot import OUT, SHAPES, SYSTEMS, MoE_BottleneckNet, load, prepare
from core import phase2
from manifolds.run import SAMPLES, EVAL_SEED
from edge_cover import graph, boundary_samples


def neighborhood(x,d,k=40):
    """Prefer the local graph unless its one-sided samples vanish at larger scale."""
    def candidates(n):
        adj,idx = graph(x,n)
        return boundary_samples(x.astype(float),adj,idx,d)[0]
    small = candidates(k)
    if len(small)<d+1 or 3*k>=len(x):
        return k,len(small),None,None
    large = candidates(3*k)
    shared = len(np.intersect1d(small,large))
    return (k if shared>=d+1 else 3*k),len(small),len(large),shared


def run(name,seed,device,root,edge_aware=False,multiscale=False,attempt=0,evaluate_tag=None):
    d = SYSTEMS[name][0]
    folder = root/name/'x64_z64'/f'seed{seed}'
    ds,x,truth,ts,_ = prepare(name,seed)
    v7 = MoE_BottleneckNet(64,intrinsic_dim=d,n_experts=2*d)
    v7.load_state_dict(torch.load(folder/'MoE/model.pth',map_location='cpu',weights_only=True))
    phase1 = torch.load(folder/'model.pth',map_location='cpu',weights_only=True)
    if any(not torch.equal(v,phase1[key]) for key,v in v7.autoencoder.state_dict().items()):
        raise ValueError('Different Phase 1 weights')
    nn,small,large,shared = 40,None,None,None
    if multiscale:
        edge_aware = True
        nn,small,large,shared = neighborhood(x.numpy(),d)
        print('NEIGHBORS',name,nn,small,large,shared,flush=True)
    family = 'scale' if multiscale else 'edge' if edge_aware else 'seed'
    tag = 'general/'+family+str(seed)
    fit_seed = seed+1000*attempt
    if attempt:
        tag = f'general/retry{seed}_{attempt}'
    if evaluate_tag:
        # A train_atlas run has already selected its initialization without a mesh.
        tag = evaluate_tag
        with (OUT/tag/f'choices_{name}.csv').open() as f:
            chosen = list(csv.DictReader(f))[-1]
        if int(chosen['data_seed'])!=seed or chosen['decision']!='accepted':
            raise ValueError('The requested projection has no admitted model.')
        fit_seed = int(chosen['seed'])
        edge_aware = multiscale = True
        nn,small,large,shared = (chosen[k] for k in ('nn','small','large','shared'))
    dest = OUT/tag/f'{name}.csv'
    if dest.exists():
        raise FileExistsError(dest)
    common = ['--device',device,'--seed',str(fit_seed)]
    a,b,c = [tag+'/'+item for item in ['charts','refined','calibrated']]
    mode = ['--auto','--edge-aware'] if edge_aware else ['--auto']
    if evaluate_tag:
        c = tag
        if not (OUT/c/f'{name}.pth').is_file():
            raise FileNotFoundError('Missing admitted model.')
    else:
        learn.train(name,learn.arguments([a,name,*mode,'--nn',str(nn),*common]),data_seed=seed,log_root=root)
        refine.refine(name,refine.arguments([b,a,name,'--uniform','--noise','.0001',*common]),
                      data_seed=seed,log_root=root)
    if attempt:
        from admission import examine
        if not examine(name,b,attempt):
            return False
    if not (OUT/c/f'{name}.pth').is_file():
        noise.run(name,noise.arguments([c,b,name,'--local-time',*common]),data_seed=seed)
    atlas = load(name,c,'cpu')
    if atlas.data_seed!=seed:
        raise ValueError('Wrong projection for atlas')
    rng = torch.Generator().manual_seed(EVAL_SEED+seed)
    initial = torch.randn((SAMPLES,x.shape[1]),generator=rng).to(device)
    rows = []
    for label,net in [('v7',v7),('atlas',atlas)]:
        net = net.eval().to(device)
        result = dict(name=name,seed=seed,model=label,K=net.moe.n_experts,d=d,
                      edge_aware=int(edge_aware),multiscale=int(multiscale),nn=nn,
                      fit_seed=fit_seed if label=='atlas' else seed,
                      boundary_small=small,boundary_large=large,persistent=shared,
                      ts=getattr(net,'switch_time',ts),sampling_seed=EVAL_SEED+seed)
        for mode in ('soft','hard'):
            samples = phase2.sample(net,ds,num_samples=SAMPLES,steps=100,t_speciation=result['ts'],
                                    hard=mode=='hard',initial_noise=initial)[0]
            vals = generate.score(label,name,mode,ds,truth.numpy(),samples.cpu().numpy())
            for key in ('w1','support'):
                result[mode+'_'+key] = vals[key]
        net = net.cpu().double()
        result.update(score.scan(net,name,seed=seed))
        checked = disk.evaluate(net,name,n=256,seed=seed)
        for domain in ('A','U'):
            data = [r for r in checked if r['domain']==domain]
            result[domain+'_active'] = len(data)
            result[domain+'_passed'] = sum(int(r['pl_pass']) for r in data)
        seam = transition.evaluate(net,name,128,seed=seed)
        for key in ('edges','gap_median','gap_p95','c1_median','overlap','cycle_jac_p95'):
            result['seam_'+key] = seam[key]
        print('HELD',result,flush=True)
        rows.append(result)
    with dest.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return True


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=SHAPES)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--edge-aware',action='store_true')
    p.add_argument('--multiscale',action='store_true')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--retry-from',help='Audit this refined tag, retry only if training checks fail.')
    mode.add_argument('--evaluate-tag',help='Evaluate an admitted train_atlas checkpoint without fitting.')
    p.add_argument('--device',default='cuda')
    p.add_argument('--root',type=Path,default=OUT/'general/log')
    cfg=p.parse_args()
    torch.set_num_threads(1)
    if cfg.retry_from:
        from admission import examine
        net = load(cfg.name,cfg.retry_from)
        if net.data_seed!=cfg.seed:
            raise ValueError('Mismatched data seed for the candidate.')
        if not examine(cfg.name,cfg.retry_from):
            for trial in range(1,4):
                if run(cfg.name,cfg.seed,cfg.device,cfg.root,True,True,trial):
                    break
            else:
                raise RuntimeError('No admissible model after three restarts.')
    else:
        run(cfg.name,cfg.seed,cfg.device,cfg.root,cfg.edge_aware,cfg.multiscale,evaluate_tag=cfg.evaluate_tag)
