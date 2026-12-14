"""Compare normal responses at the nearest segment, with identical LO observations."""
import argparse
import math
from pathlib import Path

import torch

from pilot import OUT,ROOT
from compact_direct import restore as compact
from coverage_probe import checkpoint
from normal_path import segment
from normal_probe import measure
from pair_eval import groups
from pair_extend import aligned
from pair_pool import pool
from pair_shortcut import graph,prune,target
from pair_slope import fit
from path_fit import pool as augment
from report import table
from tangent_direct import restore


@torch.no_grad()
def run(cfg):
    folder = OUT/cfg.tag
    folder.mkdir(parents=True,exist_ok=False)
    seed = cfg.seed
    prefix = 'pairO' if seed==1 else 'repeatO'
    weights = OUT/prefix/f'lo_input{seed}'
    p = pool(cfg)
    adj,_ = graph((p.a@p.axes0).cpu().double().numpy(),p.degree)
    p.ref = target(p,prune(adj)[0])
    train,ids = augment(p.raw.cpu(),'expand',folder)
    index = ids[ids>=len(p.raw)]
    if not len(index) or not (torch.equal(ids[:len(index)],index) or torch.equal(ids[-len(index):],index)):
        raise ValueError('Expected one accepted extension.')
    expanded = aligned(p,train,ids)
    chain = train[index].to(device=p.raw.device,dtype=torch.double)
    data,factor = groups(cfg,p)
    x = data['test'].to(chain)
    location = segment(chain,x)
    rows = []
    for tag in ('native','joint','directK','trainP','wideP'):
        if tag in ('native','joint'):
            net = fit(p if tag=='native' else expanded,cfg,'quad_slope',weights)
        else:
            direct = tag=='directK'
            file = f'lo{seed}/compact.pth' if direct else f'lo{seed}l4/model.pth'
            state = checkpoint(OUT/tag/file)
            if (state['name'],state['seed'],state['n'])!=('lo',seed,len(train)):
                raise ValueError('Unmatched control.')
            net = (compact if direct else restore)(p.early,state)
        net = net.to(x.device).double().eval()
        r = measure(net,chain,x,factor/math.sqrt(x.size(1)),location=location)
        rows.append(dict(seed=seed,mode=tag,**r))
        print(tag,r['zgap_steps_median'],r['ratio_median'],flush=True)
        del net
    table(folder/'normal.csv',rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--source',type=Path,default=ROOT)
    parser.add_argument('--seed',type=int,choices=(1,2,3),default=1)
    parser.add_argument('--device',default='cuda')
    parser.set_defaults(name='lo',features='input')
    torch.set_num_threads(1)
    run(parser.parse_args())
