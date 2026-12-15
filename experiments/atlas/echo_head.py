"""Neural sign constraints. Fit from training observations before any analytic checks."""
from copy import deepcopy

import torch

from basin_fit import arguments,key,model
from basin_scan import source
from basin_tangent_eval import recheck
from echo_rank import train
from origin_fit import digest
from pilot import OUT,save_state
from report import rows,table
from verify import encode


def restore(folder,name,arm,device='cpu'):
    ck = torch.load(folder/(arm+'.pth'),map_location='cpu',weights_only=True)
    if ck['stem']!=folder.name or ck['arm']!=arm:
        raise ValueError('Unexpected coordinate head')
    net = model(OUT/'basinFit'/folder.name,name).double()
    net.moe.experts.load_state_dict(ck['experts'])
    return net.to(device).eval().requires_grad_(False)


def check(base,net):
    changed = []
    for name,v in net.state_dict().items():
        if not torch.equal(v,base.state_dict()[name]):
            if not (name.startswith('moe.experts.') and '.encoder.2.' in name):
                raise ValueError(name)
            changed.append(name)
    return len(changed)


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial):
    stem = key(name,data_seed,seed,mode,trial)
    base = model(OUT/'basinFit'/stem,name).double()
    old, = rows(OUT/'basinFit'/stem/'training.csv')
    x = source(name,data_seed).high.contiguous()
    if old['observations']!=digest(x):
        raise ValueError('Unexpected training pool')
    folder = OUT/tag/stem
    folder.mkdir(exist_ok=False,parents=True)
    stats = []
    for arm in ('center','ring'):
        net = deepcopy(base)
        records = train(net,x.double(),control=arm=='center')
        changed = check(base,net)
        save_state(folder/(arm+'.pth'),dict(experts=net.moe.experts.state_dict(),stem=stem,arm=arm))
        fresh = restore(folder,name,arm)
        torch.testing.assert_close(net.state_dict(),fresh.state_dict(),rtol=0,atol=0)
        scores = net.moe.gate(encode(net,x.double()))
        meta = dict(name=name,data_seed=data_seed,seed=seed,mode=mode,trial=trial,arm=arm,
                    observations=digest(x),gate=digest(scores),changed=changed)
        stats.extend(dict(**meta,**r) for r in records)
    table(folder/'training.csv',stats)
    # Search afresh, including charts that gave no warning in the previous run.
    if name in ('torus','klein','mobius'):
        for arm in ('center','ring'):
            net = restore(folder,name,arm)
            path = folder/arm
            path.mkdir()
            with torch.enable_grad():
                recheck(net,base,path,name,data_seed,seed,mode,trial,arm)


if __name__=='__main__':
    torch.set_num_threads(1)
    run(**vars(arguments().parse_args()))
