"""Transfer both guarded displacement fits to the original time-series protocol."""
import argparse
import copy
import math
from pathlib import Path

import torch

import bounded_shift as shift
import landing_shield
from observed_transfer import make
from pilot import ROOT
from spatial_audit import counts
from spatial_fit import margins
import step_series
from verify import encode


@torch.no_grad()
def compare(ref,points):
    tags = ('shield','push')
    maps = {tag:[] for tag in tags}
    records = []
    net = copy.deepcopy(ref).double().eval()
    x = points.double()
    # The series protocol measures per-channel RMSE, without a radius factor.
    unit = .05*math.sqrt(x.size(1))
    h = torch.cat([encode(net,p) for p in x.split(256)])
    m = margins(net,h)
    for k,e in enumerate(net.moe.experts):
        sel = m[:,k]>0
        u,hk,mk = x[sel],h[sel],m[sel]
        if not len(u):
            for tag in tags:
                maps[tag].append(shift.blank(u)[0])
            continue
        y = torch.cat([net.autoencoder.decode(e(q)[0]) for q in hk.split(128)])
        layers,info = landing_shield.fit_chart(net,u,y,mk,len(u),unit,points.dtype,tags=tags)
        residuals = {t:y+f.to(points).double()(y)-u for t,f in layers.items()}
        audit = counts(u,y-u,residuals)
        idx = (mk>0).sum(1)>1
        def outside(values):
            if not idx.any():
                return mk[:0]>0
            gate = margins(net,encode(net,values[idx]))
            return (mk[idx]>0)&(gate<=0)
        initial = outside(y)
        orig = (y-u).norm(dim=1)>unit
        for tag,layer in layers.items():
            maps[tag].append(layer)
            residual = residuals[tag]
            pairs,a,b,added = audit[tag]
            final = outside(u+residual)
            bad = residual.norm(dim=1)>unit
            records.append(dict(tag=tag,expert=k,n=len(u),**info[tag],pairs=pairs,
                                old_bad=a,bad=b,added_bad=added,old_errors=int(orig.sum()),
                                errors=int(bad.sum()),added_errors=int((bad&~orig).sum()),
                                old_out=int(initial.sum()),outside=int(final.sum()),
                                lost=int((final&~initial).sum()),rescued=int((initial&~final).sum())))
        print(k,len(u),audit,flush=True)
    models = dict(base=ref)
    for tag,layers in maps.items():
        models[tag] = shift.install(ref,dict(field=layers))['field']
    return models,records


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('names',nargs='+',choices=step_series.GROUP)
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    cfg = p.parse_args()
    torch.set_num_threads(1)
    for name in cfg.names:
        step_series.run(name,cfg,update=make,builder=compare)
