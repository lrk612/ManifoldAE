"""Test whether an apparent mesh fold also reverses the neural differential."""
import argparse

import numpy as np
import torch
from torch import nn

from pilot import OUT
from coverage_probe import checkpoint
from disk import check
from readout_probe import extremes
from report import table
from tangent_direct import restore
from tangent_layers import IdentityProjection
from topology import ManifoldDataset,_mesh
from verify import encode


def reversed_edges(basis,edges,jac,inside):
    """Compare tangent orientations by projection, even across a twisted seam."""
    a,b = edges.T
    keep = inside[a] & inside[b]
    a,b = a[keep],b[keep]
    turn = np.linalg.det(basis[a].transpose(0,2,1)@basis[b])
    det = np.linalg.det(jac)
    reverse = (det[a]*det[b]*turn<0)
    return a[reverse],b[reverse],len(a),int((np.abs(turn)<.5).sum())


def fields(net,x,b):
    def coords(u):
        h = encode(net,u)
        return net.moe.gate(h),torch.stack([e.encoder(h) for e in net.moe.experts],1)
    jac = []
    for v in b.unbind(2):
        (g,z),(_,dz) = torch.func.jvp(coords,(x,),(v,))
        jac.append(dz)
    j = torch.stack(jac,2)
    lo = extremes(j.flatten(0,1))[0].view_as(g)
    return g,z,j,lo


@torch.no_grad()
def diagnose(net,name,n):
    raw,basis,edges,_,faces,*_ = _mesh(name,n)
    pr = ManifoldDataset(name,high_dim=64,seed=1).projection_matrix
    x = torch.as_tensor(raw@pr.T,device=next(net.parameters()).device)
    # The data lift is orthonormal. Retain the mesh's frame for edge comparisons.
    if not np.allclose(pr.T@pr,np.eye(pr.shape[1]),atol=1.e-6):
        raise ValueError('Nonisometric lift.')
    b = torch.as_tensor(pr@basis,device=x.device)
    blocks = [fields(net,u,v) for u,v in zip(x.split(512),b.split(512))]
    g,z,j,lo = [torch.cat(a).cpu().numpy() for a in zip(*blocks)]
    if not all(np.isfinite(q).all() for q in (g,z,j,lo)):
        raise ArithmeticError('Nonfinite tangents.')
    gap = g.max(1,keepdims=True)-g
    rows = []
    for k in range(g.shape[1]):
        for domain,margin in [('A',0.),('U',.5)]:
            cell = check(faces,g,z[:,k],k,margin)
            if cell is None:
                raise ValueError('Missing cell.')
            inside = gap[:,k]<=0 if not margin else gap[:,k]<margin
            a,c,num,uncertain = reversed_edges(basis,edges,j[:,k],inside)
            row = dict(n=n,domain=domain,sites=int(inside.sum()),edges=num,
                       uncertain_frame=uncertain,reverse=len(a),smallest=lo[inside,k].min(),**cell)
            if len(a):
                pair = np.maximum(gap[a,k],gap[c,k]).argmin()
                row.update(a=int(a[pair]),b=int(c[pair]),gap_a=gap[a[pair],k],
                           gap_b=gap[c[pair],k])
            rows.append(row)
    return rows


def run(cfg):
    state = checkpoint(OUT/cfg.tag/'model.pth')
    if state['field']!='ambient' or state['d']!=2:
        raise ValueError('This bypass uses the ambient feature.')
    folder = OUT/cfg.dest
    folder.mkdir(exist_ok=False,parents=True)
    for mode in ('fit','direct'):
        net = restore(nn.Identity(),state,False).double().to(cfg.device)
        if mode=='direct':
            net.autoencoder.enc = IdentityProjection()
        for n in cfg.grid:
            items = diagnose(net,state['name'],n)
            table(folder/f'{mode}{n}.csv',items)
            print(cfg.tag,mode,n,[(r['domain'],r['expert'],r['folds'],r['reverse'])
                                   for r in items if r['folds'] or r['reverse']],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('dest')
    p.add_argument('--grid',type=int,nargs='+',default=[96,192])
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(p.parse_args())
