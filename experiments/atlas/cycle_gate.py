"""Clean-time diagnostic. Re-encode each decoded prediction and compare it with h."""
import argparse
import copy
from pathlib import Path

import torch
from scipy.sparse.csgraph import connected_components

from pilot import ROOT, OUT, prepare, load
from prior import graph
from verify import encode
from joint_eval import evaluate
from flow_test import heldout
from coverage_probe import fields, checkpoint, pde
from report import table


class CleanGate(torch.nn.Module):
    """A clean-input diagnostic, never installed on a noisy Euler step."""
    def __init__(self,net,radius,mode):
        super().__init__()
        self.prior = net.moe.gate
        self.branches = net.moe.experts
        self.base = net.autoencoder
        self.register_buffer('radius',radius)
        self.mode = mode

    def forward(self,h):
        score = self.prior(h)
        f = torch.stack([a(h)[0] for a in self.branches],1)
        y = self.base.decode(f.flatten(0,1))
        h2 = self.base.encode(.99*y,y.new_full((len(y),1),.99)).unflatten(0,score.shape)
        energy = (h2-h[:,None]).square().sum(-1)/self.radius.square()
        penalty = energy/(.05/4)**2
        if self.mode=='nearest':
            return -penalty
        if self.mode=='prior':
            return score-penalty
        if self.mode=='bounded':
            return (score.softmax(1)+.05/score.shape[1]).log()-penalty
        raise ValueError(self.mode)


@torch.no_grad()
def groups(net,x,adj):
    labels = torch.cat([net.moe.gate(encode(net,v)).argmax(1) for v in x.split(512)]).cpu().numpy()
    parts = stray = 0
    for k in range(net.moe.n_experts):
        ids = labels==k
        if ids.any():
            count,g = connected_components(adj[ids][:,ids])
            parts += count
            stray += len(g)-int(torch.bincount(torch.from_numpy(g)).max())
    return dict(components=parts,off_main=stray)


@torch.no_grad()
def run(cfg):
    name = cfg.name
    folder = OUT/cfg.tag
    fresh = cfg.holdout_seed is not None
    if fresh and name!='lorenz':
        raise ValueError('Alternative starting points are only defined for Lorenz.')
    dest = folder/(f'cycle_{cfg.holdout_seed}.csv' if fresh else 'cycle.csv')
    if dest.exists():
        raise FileExistsError(dest)
    if name=='ks':
        tracks,scale,models = fields(name,cfg,(cfg.start,))
        net = models[cfg.start].to(cfg.device).eval()
        raw = pde.load_data(name)['diffusion_train']
        stats = checkpoint(cfg.source/'log'/name/f'x{raw.shape[1]}_z64/seed1/normalization.pth')
        x = ((raw-stats['center'])/stats['scale']).to(cfg.device)
    else:
        ds,train,_,_,_ = prepare(name,1)
        x = train.to(cfg.device)
        tracks = heldout(ds,cfg.holdout_seed).to(cfg.device)
        scale = 1./(train-train.mean(0)).square().mean().sqrt().item()
        net = load(name,cfg.start,cfg.device)
    adj,_ = graph(x.cpu().numpy(),8)
    h = encode(net,x)
    radius = (h-h.mean(0)).square().sum(-1).mean().sqrt()
    rows = []
    for tag in (('n8',) if fresh else ('base','n0','n8')):
        if tag!='base':
            ck = checkpoint(folder/tag/f'{name}.pth')
            if ck['joint']['start']!=cfg.start:
                raise ValueError('Inconsistent joint checkpoint source.')
            net.load_state_dict(ck['model'])
        models = {'gate':net}
        for mode in ('nearest','prior','bounded'):
            alt = copy.deepcopy(net)
            alt.moe.gate = CleanGate(alt,radius,mode)
            models[mode] = alt
        for r in evaluate(name,models,tracks,scale,x,2):
            extra = groups(models[r['tag']],x,adj)
            print(r['K'],tag,r['tag'],r['actual_bad'],r['unsupported'],r['accepted'],extra,flush=True)
            row = dict(start=cfg.start,trained=tag,**r,**extra)
            if fresh:
                row['holdout_seed'] = cfg.holdout_seed
            rows.append(row)
    table(dest,rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=('ks','lorenz'))
    p.add_argument('tag')
    p.add_argument('start')
    p.add_argument('--holdout-seed',type=int,help='Re-evaluate n8 on ten fresh Lorenz trajectories.')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(p.parse_args())
