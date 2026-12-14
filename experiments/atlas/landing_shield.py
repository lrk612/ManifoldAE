"""Compare shrinking a whole field with changing only its unsafe directions first."""
import copy
from functools import partial
import sys

import torch

import bounded_shift as shift
import direction_mesh
import landing_fit as lf
import landing_study
import observed_step
import return_tracks
from spatial_fit import margins
from verify import encode


TAGS = ('events','ray','shield','push_ray','push')


def near_passing(x,r):
    """Bound memory when a high-dimensional cloud contains many marginal pairs."""
    edges = lf.pairs(x,r)
    def size(t,idx):
        i,j = idx.T
        return (t[i]-t[j]).norm(dim=1)
    block = max(1,2**22//x.size(1))
    def norms(t):
        return torch.cat([size(t,i) for i in edges.split(block)])
    dx,dr = norms(x),norms(r)
    idx = torch.where(dr<dx)[0]
    if len(idx)>150000:
        idx = idx[(dr[idx]/dx[idx]).topk(150000).indices]
    return edges[idx],dx[idx],dr[idx]


def protect_rows(net,x,y,m,B,bound):
    """The shortlist speeds up fitting only. All pairs are checked at acceptance."""
    r = y-x
    edges,dx,dr = near_passing(x,r)
    i,j = edges.T
    diff = B[i]-B[j]
    limit = .75*dx+.25*dr
    error = r.norm(dim=1)
    data = torch.where(error<=bound)[0]
    point = .75*bound+.25*error[data]
    shared = (m>0).sum(1)>1
    # Only preserve a claim that both x and y already satisfy.
    old = margins(net,encode(net,y[shared])) if shared.any() else m[:0]
    want = torch.where(m[shared]>0,.5*old.clamp_min(0.),0.)

    def rows(p):
        move = B@p
        res = r+move
        terms = [lf.ball(B[data],res[data],point,96),
                 lf.ball(diff,res[i]-res[j],limit,256)]
        if len(old):
            # contact() asks for half of want, i.e. a quarter of positive slack.
            terms.append(lf.contact(net,(y+move)[shared],B[shared],want,128))
        return tuple(torch.cat(v) for v in zip(*terms))
    return rows,len(i)


def repair(rows,p,bound,steps=16):
    for i in range(steps):
        blocks,axes,deficit = rows(p)
        if not len(deficit):
            return p,i
        p = p+1.05*lf.project(blocks,axes,deficit.clamp_max(bound))
    return p,steps


def fit_chart(net,x,y,m,n,unit,dtype,*,tags=TAGS):
    basis = shift.design(y[:n]) if n>=2 else None
    if basis is None:
        z,_ = shift.blank(y)
        empty = dict(near=0,risk=0,step=0.,bound=0.,iterations=0,change=0.)
        return {k:z for k in tags},{k:empty for k in tags}
    origin,width,c,A,gram,chol = basis
    E = shift.kernel((y[n:]-origin)/width,c)
    L = torch.linalg.cholesky(chol@chol.T+E.T@E)
    B = torch.linalg.solve_triangular(L,torch.cat((A,E)).T,upper=False).T
    rows,count = protect_rows(net,x,y,m,B,unit)
    init = B.T@(x-y)
    goal = lf.refine(net,B,x,y,m,None,init,unit)
    layers,stats = {},{}
    for name,start in [('events',init),('ray',init),('shield',init),('push_ray',goal),('push',goal)]:
        if name not in tags:
            continue
        p,steps = repair(rows,start,unit) if name in ('shield','push') else (start,0)
        W = torch.linalg.solve_triangular(L.T,p,upper=True)
        layer,info = shift.bounded(basis,W)
        if name=='events':
            a,risk = 1.,0
        else:
            native = copy.deepcopy(layer).to(dtype).double()
            layer,risk,a = lf.protected(net,x,y,m,native,unit)
        layers[name] = layer
        shift_norm = float((p-start).norm()/start.norm().clamp_min(1.e-12))
        stats[name] = dict(near=count,risk=risk,step=a,bound=info['after'],
                           iterations=steps,change=shift_norm)
    return layers,stats


def mesh(net,x):
    base = observed_step.variants(net,x)[0]['raw_safe']
    return lf.compare(base,x,solver=fit_chart,tags=TAGS)


if __name__=='__main__':
    mode = sys.argv.pop(1)
    if mode=='tracks':
        builder = partial(landing_study.tracks,solver=fit_chart,tags=TAGS)
        return_tracks.main(builder,extra=(20270418,20270425))
    elif mode=='mesh':
        direction_mesh.main(mesh)
    else:
        raise ValueError('Expected tracks or mesh.')
