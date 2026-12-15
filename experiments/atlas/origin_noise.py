"""Does the response transfer survive full diffusion noise at the .99 endpoint?"""
import argparse

import torch

from pilot import OUT, SHAPES, load
from report import table
import topology


def tangential(eps,basis):
    return (basis @ (basis.mT @ eps.unsqueeze(-1))).squeeze(-1)


@torch.no_grad()
def evaluate(net,x,basis,eps):
    # The full observation has exactly the diffusion law. The coupled control
    # removes only normal noise and is not a deployable preprocessing step.
    tangent = tangential(eps,basis)
    scale = (x-x.mean(0)).square().sum(1).mean().sqrt()
    def predict(points):
        out = []
        for a in points.split(512):
            t = a.new_full((len(a),1),.99)
            soft,g = net(a,t)
            hard,_ = net(a,t,hard=True)
            out.append((soft,hard,g.squeeze(-1)))
        return [torch.cat(part) for part in zip(*out)]
    soft,hard,g = predict(.99*x+.01*eps)
    ref_soft,ref_hard,ref_g = predict(.99*x+.01*tangent)
    _,_,clean = predict(.99*x)
    def changes(a,b):
        return int((a.argmax(1)!=b.argmax(1)).sum())
    meta = dict(n=len(x),normal_flips=changes(g,ref_g),full_flips=changes(g,clean),
                tangent_flips=changes(ref_g,clean),normal_tv=float(.5*(g-ref_g).abs().sum(1).mean()))
    for key,y,ref in [('soft',soft,ref_soft),('hard',hard,ref_hard)]:
        for label,residual in [('full',y-x),('tangent',ref-x),('normal',y-ref)]:
            err = residual.norm(dim=1)/scale
            meta[key+'_'+label] = float(err.square().mean().sqrt())
            meta[key+'_'+label+'_max'] = float(err.max())
    return meta


def draws(net,name,seed):
    """Couple the full and tangential observations across training arms."""
    if net.data_seed!=seed:
        raise ValueError('Inconsistent observation projection')
    n = 64
    native,basis = topology._mesh(name,n*n if name=='circle' else n)[:2]
    projection = topology.ManifoldDataset(name,high_dim=64,seed=seed).projection_matrix
    lift = torch.from_numpy(projection).double()
    x = torch.from_numpy(native) @ lift.T
    frame = torch.linalg.qr(lift @ torch.from_numpy(basis)).Q
    for draw in (9911,9912,9913):
        eps = torch.randn(x.shape,generator=torch.Generator().manual_seed(draw),dtype=x.dtype)
        yield dict(draw=draw,**evaluate(net,x,frame,eps))


def run(args):
    name = args.name
    rows = []
    for source in args.sources:
        net = load(name,f'{source}/transfer/{args.mode}/s{args.seed}').double()
        for row in draws(net,name,args.data_seed):
            rows.append(dict(name=name,mode=args.mode,seed=args.seed,source=source,**row))
    folder = OUT/args.tag/args.mode/f's{args.seed}'
    folder.mkdir(exist_ok=True,parents=True)
    table(folder/f'{name}.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('mode',choices=('clean','diffusion'))
    p.add_argument('name',choices=SHAPES)
    p.add_argument('--sources',nargs='+',required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--data-seed',type=int,default=1)
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args)
