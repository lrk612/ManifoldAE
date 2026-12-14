"""Use unordered training observations for decoder fitting on five analytic manifolds."""
import argparse
import copy
import math

import torch

from direction_mesh import run
from pact_decode import fit,training_ties
from pact_readout import check
from pilot import OUT,SHAPES,neighbors,prepare


def chords(x,k=8):
    """All distinct undirected k-nearest-neighbor chords. No ground-truth coordinates."""
    if x.ndim!=2 or not 0<k<len(x):
        raise ValueError('Invalid neighbor count or observations.')
    j = neighbors(x,k)
    i = torch.arange(len(x),device=x.device)[:,None].expand_as(j)
    edges = torch.stack([i,j],2).reshape(-1,2).sort(1).values.unique(dim=0)
    a,b = x[edges].unbind(1)
    valid = (b-a).norm(dim=1)>1.e-10
    a,b = a[valid],b[valid]
    return a,b,b-a,b-a


def build(net,x,name,cfg):
    data = chords(x.double())
    p,v,pair,stats = training_ties(copy.deepcopy(net).double(),data)
    unit = math.sqrt(len(x))/float((x-x.mean(0)).norm())
    ts = prepare(name,1)[3] if cfg.seed==1 else net.switch_time
    models = {'start':net}
    rows = []
    for tag in ('fit','repair'):
        model = copy.deepcopy(net)
        with torch.enable_grad():
            fit(model,x,x,p.to(x),v.to(x),pair,unit,ts,tag=='repair',cfg)
        check(net,model)
        rows.append(dict(tag=tag,edges=len(data[0]),**stats))
        models[tag] = model
        path = OUT/cfg.tag/str(cfg.seed)/name/(tag+'.pth')
        torch.save([e.decoder.state_dict() for e in model.moe.experts],path)
    return models,rows


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('--device',default='cuda')
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--size',type=int,default=64)
    p.add_argument('--names',nargs='+',default=SHAPES,choices=SHAPES)
    cfg = p.parse_args()
    cfg.observed = False
    torch.set_num_threads(1)
    for name in cfg.names:
        run(name,cfg,lambda net,x:build(net,x,name,cfg))
