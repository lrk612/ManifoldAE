"""Probe a trained chart under signed normal perturbations, without correcting it."""
import argparse

import torch

from pilot import OUT, SHAPES, load
import topology
from report import table


@torch.no_grad()
def robustness(net,name,seed,n=64,amount=.02):
    # Test the curved normals in the native subspace, excluding easy lift directions.
    native,basis = topology._mesh(name,n*n if name=='circle' else n)[:2]
    p = topology.ManifoldDataset(name,high_dim=64,seed=seed).projection_matrix
    lift = torch.from_numpy(p).double()
    x = torch.from_numpy(native) @ lift.T
    q = torch.linalg.qr(lift).Q
    tangent = torch.linalg.qr(lift @ torch.from_numpy(basis)).Q
    d = tangent.shape[-1]
    native_frame = torch.linalg.qr(q.T @ tangent,mode='complete').Q
    normal = (q @ native_frame[:,:,d:]).mT
    size = (x-x.mean(0)).square().sum(1).mean().sqrt()
    probes = x[:,None]+amount*size*torch.cat((normal,-normal),1)
    k = probes.size(1)

    def outputs(points):
        parts = []
        for u in points.split(512):
            h = net.autoencoder.encode(.99*u,u.new_full((len(u),1),.99))
            f,g = net.moe.expert_outputs(h)
            y = net.autoencoder.decode(f.flatten(0,1)).unflatten(0,g.shape)
            parts.append((g,y))
        return [torch.cat(col) for col in zip(*parts)]

    g,y = outputs(x)
    idx = torch.arange(len(x))
    hard = g.argmax(1)
    a,b = outputs(probes.flatten(0,1))
    owner = a.argmax(1)
    pos = torch.arange(len(a))
    base = idx.repeat_interleave(k)
    routed = b[pos,owner]
    # Separate switching from movement of the fixed original expert.
    fixed = b[pos,hard[base]]
    shift = (fixed-y[idx,hard][base]).norm(dim=1)/(amount*size)
    error = (routed-x[base]).norm(dim=1)/size
    soft = ((b*a[:,:,None]).sum(1)-x[base]).norm(dim=1)/size
    delta = .5*(a-g[base]).abs().sum(1)
    return dict(inputs=len(x),probes=len(a),amount=amount,changes=int((owner!=hard[base]).sum()),
                gate_tv=float(delta.mean()),gate_max=float(delta.max()),
                normal_gain=float(shift.square().mean().sqrt()),normal_max=float(shift.max()),
                soft=float(soft.square().mean().sqrt()),hard=float(error.square().mean().sqrt()),
                hard_max=float(error.max()),outside=int((error>.05).sum()))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('mode',choices=('clean','diffusion'))
    p.add_argument('name',choices=SHAPES)
    p.add_argument('--sources',nargs='+',required=True)
    p.add_argument('--data-seed',type=int,default=1)
    p.add_argument('--seed',type=int,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    rows = []
    for source in args.sources:
        tag = f'{source}/transfer/{args.mode}/s{args.seed}'
        model = load(args.name,tag).double()
        if model.data_seed!=args.data_seed:
            raise ValueError('Different test projection')
        rows.append(dict(name=args.name,mode=args.mode,seed=args.seed,source=source,
                         **robustness(model,args.name,args.data_seed)))
    folder = OUT/args.tag/args.mode/f's{args.seed}'
    folder.mkdir(exist_ok=True,parents=True)
    table(folder/f'{args.name}_probe.csv',rows)
