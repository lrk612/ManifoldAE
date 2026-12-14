"""Repeat the chart-selection decision and resolve marginal LO chords in double precision."""
import argparse
from pathlib import Path
import torch

from observed_transfer import make
from pilot import OUT,ROOT
from report import table
from spatial_fit import margins
from step_field import field_inputs,training_edges
from step_series import guard
from verify import encode


@torch.no_grad()
def ratios(x,r,i,j):
    def block(a,b):
        return (r[a]-r[b]).norm(dim=1)/(x[a]-x[b]).norm(dim=1)
    return torch.cat([block(a,b) for a,b in zip(i.split(128),j.split(128))])


@torch.no_grad()
def main(cfg):
    dest = OUT/cfg.tag/'lo'
    dest.mkdir(exist_ok=False,parents=True)
    _,scale,net,x,_ = field_inputs('lo',cfg)
    model = make(net,x)
    edges = training_edges(x)
    records = []
    for turn in range(3):
        for row in guard(model,x,edges,scale):
            records.append(dict(turn=turn,**row))
    table(dest/'repeat.csv',records)
    # Keep the same candidate masks, graph and selected strengths. Re-evaluate
    # each edge on the native field, including the encoder and decoder in fp64.
    h = torch.cat([encode(model,u) for u in x.split(64)])
    use = margins(model,h)>0
    del h
    i,j = edges
    out = []
    for dtype in (torch.float32,torch.float64):
        model.to(dtype=dtype)
        for k,e in enumerate(model.moe.experts):
            ids = use[:,k]
            valid = ids[i]&ids[j]
            remap = ids.long().cumsum(0)-1
            t = x[ids].to(dtype=dtype)
            r = torch.cat([model.autoencoder.decode(e(encode(model,u))[0])-u for u in t.split(32)])
            rho = ratios(t,r,remap[i[valid]],remap[j[valid]])
            if not torch.isfinite(rho).all():
                raise ValueError('Unresolved LO edge.')
            order = (rho-1).abs().argmin()
            out.append(dict(expert=k,bits=32 if dtype==torch.float32 else 64,edges=len(rho),
                            bad=int((rho>=1).sum()),near=int(((rho-1).abs()<1.e-4).sum()),
                            closest=float(rho[order]),a=int(i[valid][order]),b=int(j[valid][order])))
            print(out[-1],flush=True)
            del t,r
    table(dest/'edges.csv',out)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--source',type=Path,default=ROOT)
    parser.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    main(parser.parse_args())
