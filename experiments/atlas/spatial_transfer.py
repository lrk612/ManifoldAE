"""Fixed-width residual regressions on native fields and multivariate series."""
import argparse
import math
from pathlib import Path

import torch

import chart_regression
from chart_guard import system
from observed_transfer import make,periodic
from pilot import ROOT
from spatial_fit import TAGS,basis,install,margins,overlap_caps
from spatial_guard import solve
import step_field
import step_series
from verify import encode


def proposal(z,r):
    """Fit a ridge residual on the same local affine basis, without any geometry labels."""
    # Construct positions and widths in code space before introducing the wide output.
    layer = chart_regression.regress(z,z[:,:1],1,max(32,math.ceil(6*len(z)/64)),max_centers=64)
    if len(layer.c):
        A = layer.design(z)
        G,H = system(A,r,z.new_ones(len(z)),[])
        layer.coef = torch.linalg.solve(G,H).reshape(len(layer.c),z.size(1)+1,r.size(1))
    else:
        layer.coef = r.new_empty((0,0,r.size(1)))
    return layer


def calibrate(ref,k,x,h,radius):
    size = 64 if x.size(1)>1024 else 512
    def decode(v):
        f,z = ref.moe.experts[k](v)
        return ref.autoencoder.decode(f),z
    if len(x):
        y,z = [torch.cat(part) for part in zip(*(decode(v) for v in h.split(size)))]
    else:
        d = ref.moe.experts[k].decoder[0].in_features
        y,z = x,x.new_empty((0,d))
    r = (y-x).double()
    z = z.double()
    layer = proposal(z,r)
    info = dict(expert=k,n=len(x),centers=len(layer.c))
    if not len(layer.c):
        return layer,{t:(z.new_zeros(1),dict(**info,tag=t)) for t in TAGS}
    B = basis(layer,z)
    v = layer(z)
    caps,check = overlap_caps(ref,x,h,y,v.to(x),k)
    results = solve(x.double(),r,v,B,z.new_ones(len(x)),.05*radius,caps.double())
    for tag,(beta,row) in results.items():
        degree,old,lost,failed = check((B@beta).to(x))
        if tag=='protected' and failed:
            beta.zero_()
            degree,old,lost,failed = check((B@beta).to(x))
            row.update(minimum=0.,mean=0.,maximum=0.,after=row['before'],shrink=0.)
            if failed:
                raise ArithmeticError('Nonreproducible overlap control.')
        row.update(**info,tag=tag,caps=int((caps<1.).sum()),ordered=degree,outside=old,
                   lost=lost,reserve_fail=failed)
    return layer,results


@torch.no_grad()
def build(ref,x):
    """Identical rules for every active training chart. Keep empty charts empty."""
    size = 64 if x.size(1)>1024 else 512
    radius = float((x-x.mean(0)).norm()/len(x)**.5)
    h = torch.cat([encode(ref,u) for u in x.split(size)])
    use = margins(ref,h)>0
    maps,log,weights = [],[],{t:[] for t in TAGS}
    for k in range(use.size(1)):
        ids = use[:,k]
        layer,steps = calibrate(ref,k,x[ids],h[ids],radius)
        maps.append(layer)
        for tag,(beta,row) in steps.items():
            weights[tag].append(beta)
            log.append(row)
        if len(layer.c):
            print(k,int(ids.sum()),len(layer.c),[round(s['mean'],4) for _,s in steps.values()],flush=True)
    full = chart_regression.install(ref,maps,x.size(1))
    return dict(relative=ref,ridge=full,**install(full,weights)),log


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('names',nargs='+',choices=(*step_series.GROUP,'lo','cylinder','fhn_stable'))
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    cfg = p.parse_args()
    torch.set_num_threads(1)
    for name in cfg.names:
        print(name,flush=True)
        if name in step_series.GROUP:
            step_series.run(name,cfg,update=make,builder=build)
        else:
            loader = periodic if name=='fhn_stable' else step_field.field_inputs
            step_field.run(name,cfg,load=loader,update=make,builder=build)
