"""Held-out reconstruction, overlap checks and generation for genuine encoder changes."""
import argparse
import torch

from arc_eval import scores
from arc_search import options,tracks
from chord_check import generation
from connected_fit import inputs
from edge_fit import load,TAGS
from pilot import OUT
from report import table
from scale_fit import build
from verify import encode


def setup(cfg):
    folder = OUT/cfg.tag
    folder.mkdir(parents=True,exist_ok=False)
    raw,_,x,scale,ts,ds = inputs(cfg)
    base = build(raw,x,cfg.fit)['base'].double()
    bank = load(base,x,cfg.weights,cfg.tags)
    h = encode(base,x[:128].double())
    for model in bank.values():
        if not torch.equal(model.moe.gate(h),base.moe.gate(h)):
            raise ValueError('Changed reference scores.')
        for k,e in enumerate(model.moe.experts):
            z = e.encoder(h)
            if not torch.equal(model.autoencoder.decode(e.decoder(z)),
                               base.autoencoder.decode(base.moe.experts[k].decoder(z))):
                raise ValueError('Changed inverse.')
    return folder,bank,x,scale,ts,ds


@torch.no_grad()
def run(cfg):
    if cfg.train:
        raise ValueError('Do not mix training and held-out scores.')
    folder,bank,x,scale,ts,ds = setup(cfg)
    if cfg.sample:
        for model in bank.values():
            model.float()
        for seed in cfg.seeds:
            result = generation(cfg,bank,ds,scale,ts,seed=seed)
            table(folder/f'{seed}.csv',[dict(seed=seed,**r) for r in result])
            print(seed,[round(r['soft_w1'],7) for r in result],flush=True)
        return
    evaluate(cfg,folder,bank,x,scale,ts,tracks(cfg,x,ds))


@torch.no_grad()
def evaluate(cfg,folder,bank,x,scale,ts,splits):
    records = []
    for split,v in splits:
        for r in scores(cfg,bank,v[0].double(),scale,x.double(),ts):
            records.append(dict(split=split,**r))
            print(split,r['tag'],r['tie_fail'],r['tie'],r['secants'],round(r['hard'],7),flush=True)
    table(folder/'scores.csv',records)


def config(p=None):
    if p is None:
        p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',required=True)
    p.add_argument('--tags',nargs='+',default=list(TAGS))
    return options(p)


if __name__=='__main__':
    run(config())
