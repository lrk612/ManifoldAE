"""Blocked feature regression and transfer to one-dimensional spatial PDE charts."""
import argparse
import copy
from pathlib import Path

import torch

from pilot import OUT,ROOT
from chart_step import Updated
from coverage_probe import checkpoint,fields,pde
from graph_limit import trajectory
from pde_transfer import even
from pde.evaluate import SAMPLES,generation_distance,reconstruct,sample
from report import table
from step_eval import explicit,same_cover
from step_series import guard,evaluate
from verify import encode


@torch.no_grad()
def blocked(net,x):
    """Accumulate the cycle metric's double-precision normal equations by batch."""
    h = torch.cat([encode(net,u) for u in x.split(64)])
    scale = (h-h.mean(0)).square().sum(1).mean().sqrt()
    radius = (x-x.mean(0)).square().sum(1).mean().sqrt()
    gram = h.new_zeros((h.size(1),h.size(1)),dtype=torch.double)
    rhs = h.new_zeros((h.size(1),x.size(1)),dtype=torch.double)
    for expert in net.moe.experts:
        for u,v in zip(x.split(64),h.split(64)):
            y = net.autoencoder.decode(expert(v)[0])
            a = (v-encode(net,y)).double()/scale
            b = (u-y).double()/radius
            weight = (.05**2+b.square().sum(1,keepdim=True)).rsqrt()
            f = a*weight
            gram.addmm_(f.T,f)
            rhs.addmm_(f.T,b*weight)
    ridge = 1.e-5*gram.diagonal().mean()
    if not ridge>0:
        raise ValueError('Uninformative training cycles.')
    gram.diagonal().add_(ridge)
    return scale,torch.linalg.solve(gram,rhs).to(x)


def training_edges(x):
    """Symmetric 40-neighbor graph in native field space."""
    d = torch.cdist(x,x)
    d.fill_diagonal_(torch.inf)
    which = d.topk(40,largest=False).indices
    a = torch.zeros_like(d,dtype=torch.bool)
    a.scatter_(1,which,True)
    i,j = torch.where((a|a.T).triu(1))
    keep = torch.cat([(x[u]-x[v]).norm(dim=1)>1.e-10
                      for u,v in zip(i.split(256),j.split(256))])
    return i[keep],j[keep]


def field_inputs(name,cfg):
    tracks,scale,models = fields(name,cfg,('matched',))
    net = models['matched'].to(cfg.device).eval().requires_grad_(False)
    raw = pde.load_data(name)['diffusion_train']
    stats = checkpoint(cfg.source/'log'/name/f'x{raw.shape[1]}_z64/seed1/normalization.pth')
    x = ((raw-stats['center'])/stats['scale']).to(cfg.device)
    ts = checkpoint(OUT/'pde_transfer/matched'/f'{name}_refined.pth')['ts']
    return tracks,scale,net,x,ts


@torch.no_grad()
def run(name,cfg,builder=None,*,load=field_inputs,update=None):
    dest = OUT/cfg.tag/name
    dest.mkdir(parents=True,exist_ok=False)
    tracks,scale,net,x,ts = load(name,cfg)
    print('field',name,x.shape,ts,flush=True)
    full = Updated(copy.deepcopy(net),x,fit=blocked).eval() if update is None else update(net,x)
    relative = copy.deepcopy(full)
    table(dest/'guard.csv',guard(relative,x,training_edges(x),scale))
    models = dict(base=net,step=full,relative=relative)
    if builder is not None:
        models,log = builder(relative,x)
        table(dest/'fit.csv',log)
    seq,edges = trajectory(tracks)
    edges = tuple(i.to(seq.device) for i in edges)
    test = even(seq,1000)
    truth = even(test,SAMPLES)
    noise = torch.randn(truth.shape,generator=torch.Generator().manual_seed(20261129)).to(x.device)
    diff = same_cover(models,seq[:32],ts)
    rows = []
    for key,model in models.items():
        row = dict(name=name,tag=key,K=2,d=1,soft_check=diff[key],noisy_check=explicit(model,x[:32],ts),
                   **evaluate(model,seq,edges,scale))
        if rows and any(row[k]!=rows[0][k] for k in ('n','edges','secants','switches')):
            raise ValueError('Changed the chart cover.')
        for hard,label in [(False,'soft'),(True,'hard')]:
            y = reconstruct(model,test,hard)
            row[label+'_nrmse'] = float((y-test).square().mean().sqrt())*scale
            pred,_ = sample(model,noise,ts,hard)
            row[label+'_w1'] = generation_distance(truth,pred)*scale
        print(name,key,row['hard_nrmse'],row['soft_nrmse'],row['bad'],flush=True)
        rows.append(row)
    table(dest/'scores.csv',rows)
    return models,x,seq,scale


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('name',choices=('lo','cylinder'))
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    cfg = p.parse_args()
    torch.set_num_threads(1)
    run(cfg.name,cfg)
