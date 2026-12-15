"""Audit the actual descendants relative to Quarter on independent trajectories."""
import argparse

import torch

from chord_base import dataset,path
from chord_seams import partition
from flow_test import heldout
from island_fit import ARMS,model,triggered
from island_replay import replay
from pilot import OUT
from report import table
from sector_split_eval import audit


def relative(net,base_k):
    # The reference gate already has ancestors. Hide that older generation from
    # the relative handoff and collision accounting, without changing scores.
    if net.moe.n_experts==base_k:
        net.moe.gate = torch.nn.Sequential(net.moe.gate)
    elif net.moe.gate.k!=base_k:
        raise ValueError('Expected a direct split of Quarter')
    return net


@torch.no_grad()
def run(tag,data_seed,seed,mode,test_seed,root='islandFit'):
    key = root,data_seed,seed,mode
    ds = dataset(data_seed)
    dest = OUT/path(tag,*key[1:])/f'test{test_seed}'
    dest.mkdir(exist_ok=False,parents=True)
    changed = triggered(*key)
    nets = {a:model(*key,a).double().eval() for a in ARMS}
    base = nets['quarter']
    if not changed:
        for net in nets.values():
            torch.testing.assert_close(net.state_dict(),base.state_dict(),atol=0,rtol=0)
    if test_seed==451177:
        matched = replay(ds,heldout(ds,test_seed).double(),nets,data_seed,seed,mode)
        if matched:
            table(dest/'replay.csv',matched)
    models = [(a,relative(n,base.moe.n_experts)) for a,n in nets.items() if changed or a=='quarter']
    audit(dest,seed,models,ds,ds.high,test_seed,partition,baseline='quarter')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('--root',default='islandFit')
    p.add_argument('--data-seed',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--mode',choices=('clean','diffusion'),required=True)
    p.add_argument('--test-seed',type=int,choices=(451177,451178),default=451178)
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
