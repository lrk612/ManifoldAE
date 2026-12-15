"""Compare new split directions on strongly contracted but not inverted pairs."""
import argparse
from copy import deepcopy

import torch

from chord_base import dataset,path
from chord_train import MARGIN,model
from join_train import fit
from origin_fit import digest
from pilot import OUT,save_state
from report import table
from sector_split import targets,teach


def labels(teachers,added,arm):
    if arm not in MARGIN:
        raise ValueError(arm)
    # Keep old residual targets fixed. Only the additional branches change teacher.
    return {k:(idx,{'branch':v['spatial' if k in added and arm=='axis' else 'residual']})
            for k,(idx,v) in teachers.items()}


def train(tag,root,data_seed,seed,mode,device):
    folder = OUT/path(root,data_seed,seed,mode)
    dest = OUT/tag/f'{data_seed}_{seed}_{mode}_margin.csv'
    if dest.exists() or any((folder/(a+'.pth')).exists() for a in MARGIN):
        raise FileExistsError(folder)
    key = root,data_seed,seed,mode
    base = model(*key,'difference',device)
    x = dataset(data_seed).high.to(device).contiguous()
    h,teachers,screen = targets(base,x,fallback=.25)
    added = {r['expert'] for r in screen if r.get('extra',0)}
    rows = []
    for arm in MARGIN:
        meta = dict(data_seed=data_seed,seed=seed,mode=mode,arm=arm)
        if added:
            net = deepcopy(base)
            teach(net,h,labels(teachers,added,arm),'branch',seed)
            info = fit(net,x,seed,'difference')
            state = dict(parents=list(teachers),model=net.state_dict())
        else:
            net = model(*key,'residual',device)
            info = dict(observations=digest(x),steps=0,batch=0,gate='',edges='',candidates='',graph='')
            state = dict(reuse='residual')
        save_state(folder/(arm+'.pth'),dict(**meta,**state))
        other = model(*key,arm,device)
        torch.testing.assert_close(other.state_dict(),net.state_dict(),atol=0,rtol=0)
        if net.moe.n_experts!=8+len(teachers):
            raise ValueError('Mismatch in selected charts')
        rows.append(dict(**meta,added=len(added),k=net.moe.n_experts,
                         parameters=sum(p.numel() for p in net.parameters()),
                         **{k:info[k] for k in ('observations','steps','batch','gate','edges','candidates','graph')}))
    dest.parent.mkdir(exist_ok=True,parents=True)
    table(dest,rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('root')
    p.add_argument('--data-seed',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--mode',choices=('clean','diffusion'),required=True)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    train(**vars(p.parse_args()))
