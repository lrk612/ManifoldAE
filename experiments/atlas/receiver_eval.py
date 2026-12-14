"""Score receiver, paired-training and fixed-gate controls on the very same inputs."""
import argparse

import torch

from arc_eval import scores
from arc_search import options,tracks
from chord_check import generation
from connected_fit import inputs
from pilot import OUT
from receiver_gate import models
from report import table
from scale_fit import build


def verify_codes(bank,x,ts):
    """Verify exact forward equality, including the observed-state inverse step."""
    base = bank['base']
    t = torch.linspace(ts,.99,len(x),device=x.device,dtype=x.dtype)[:,None]
    noise = torch.randn(x.shape,generator=torch.Generator().manual_seed(11)).to(x)
    for u,step in ((.99*x,torch.full_like(t,.99)),(t*x+(1.-t)*noise,t)):
        h = base.autoencoder.encode(u,step)
        z = [e.encoder(h) for e in base.moe.experts]
        for tag,net in bank.items():
            features = net.autoencoder.encode(u,step)
            if not torch.equal(features,h):
                raise ValueError('Changed diffusion features.')
            for k,e in enumerate(net.moe.experts):
                if not torch.equal(z[k],e.encoder(features)):
                    raise ValueError(f'{tag} changed coordinates of expert {k}.')
            if tag in ('fixed','inverse'):
                old = bank['wide'] if tag=='fixed' else base
                if not torch.equal(net.moe.gate(features),old.moe.gate(h)):
                    raise ValueError('Fixed gate is not fixed.')


def setup(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    raw,_,x,scale,ts,ds = inputs(cfg)
    base = build(raw,x,cfg.fit)['base'].double()
    bank = models(cfg,x,base)
    verify_codes(bank,x[:128].double(),ts)
    return dest,bank,x,scale,ts,ds


@torch.no_grad()
def run(cfg):
    if cfg.train:
        raise ValueError('Evaluation requires held-out trajectories.')
    folder,bank,x,scale,ts,ds = setup(cfg)
    if cfg.sample:
        bank = {tag:m.float() for tag,m in bank.items() if tag!='fixed'}
        for seed in cfg.seeds:
            rows = generation(cfg,bank,ds,scale,ts,seed=seed)
            table(folder/f'{seed}.csv',[dict(seed=seed,**r) for r in rows])
            print(seed,[round(r['soft_w1'],7) for r in rows],flush=True)
        return
    results = []
    for split,v in tracks(cfg,x,ds):
        for r in scores(cfg,bank,v[0].double(),scale,x.double(),ts):
            print(split,r['tag'],r['tie_fail'],r['tie'],round(r['soft'],7),
                  round(r['hard'],7),r['secants'],flush=True)
            results.append(dict(split=split,**r))
    table(folder/'scores.csv',results)


def config(p=None):
    if p is None:
        p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--decoders',required=True)
    p.add_argument('--weights',required=True)
    return options(p)


if __name__=='__main__':
    run(config())
