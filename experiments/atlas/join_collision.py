"""Intersections of learned chart coordinates on held-out trajectories, for evaluation only."""
import argparse
from pathlib import Path
import numpy as np
import torch

from chart_boundary import segments
from crossing_probe import refine, solve
from flow_test import heldout
from flow_witness import evaluate, integrate, starts, train_stats
from join_train import ARMS, SPLIT, network
from origin_fit import digest
from pilot import OUT, prepare
from report import table
from spatial_fit import margins
from verify import encode


def brackets(ids,z,length,block=128):
    """All nonincident pairs, screened by closed chord bounding boxes in R^2."""
    p,q = z[ids],z[ids+1]
    lo,hi = torch.minimum(p,q).numpy(),torch.maximum(p,q).numpy()
    v = ids.numpy()
    count = 0
    for begin in range(0,len(ids),block):
        r = slice(begin,begin+block)
        adjacent = (v[r,None]+1==v[None,:]) & (v[r,None]//length==v[None,:]//length)
        eligible = (v[r,None]<v[None,:]) & ~adjacent
        count += int(eligible.sum())
        for k in (0,1):
            eligible &= (lo[r,None,k]<=hi[None,:,k]) & (hi[r,None,k]>=lo[None,:,k])
        i,j = np.nonzero(eligible)
        if len(i):
            a,b = ids[i+begin],ids[j]
            start,active = solve(z[a+1]-z[a],z[b+1]-z[b],z[b]-z[a])
            take = active & ((start>0)&(start<1)).all(1)
            if take.any():
                yield torch.stack((a[take],b[take]),1),start[take]
    expected = len(v)*(len(v)-1)//2-int((np.diff(v)==1).sum())
    if count!=expected:
        raise ValueError('Incorrect nonincident pair count')


def intersections(net,k,h,tracks,ids,unit):
    layer = net.moe.experts[k].encoder
    n = tracks.size(1)
    def code(x):
        return layer(encode(net,x))
    z = layer(h)
    # The chord search provides initial guesses, not certificates of a crossing.
    guessed = accepted = top = 0
    best = None
    for pair,s in brackets(ids,z,n):
        guessed += len(pair)
        for idx,t in zip(pair.split(512),s.split(512)):
            flat = idx.flatten()
            data = segments(tracks,flat//n,flat%n)
            x,params,ok,gap = refine(code,data,t,'hermite')
            features = encode(net,x)
            member = (margins(net,features)[:,k]>0).view(-1,2).all(1)
            owner = (net.moe.gate(features).argmax(1)==k).view(-1,2).all(1)
            dist = (x[::2]-x[1::2]).norm(dim=1)*unit
            hit = ok & member & (dist>1.e-5)
            accepted += int(hit.sum())
            top += int((hit&owner).sum())
            if not hit.any():
                continue
            j = int(dist.masked_fill(~hit,-1.).argmax())
            if best is None or float(dist[j])>best['distance']:
                best = dict(first=int(idx[j,0]),second=int(idx[j,1]),u=float(params[j,0]),
                            v=float(params[j,1]),code_gap=float(gap[j]),distance=float(dist[j]),
                            both_top=int(owner[j]))
    adjacent = int(((ids[1:]-ids[:-1])==1).sum())
    row = dict(segments=len(ids),pairs=len(ids)*(len(ids)-1)//2-adjacent,chords=guessed,
               hermite=accepted,top=top)
    if best:
        row.update(best)
    return row


class Lorenz:
    """Use the same ten initial states, then restart each candidate interval locally."""
    def __init__(self,ds,tracks,test_seed=None):
        from scipy.integrate import solve_ivp
        from flow_witness import rhs
        self.solve = solve_ivp
        self.rhs = rhs
        self.stats = train_stats(ds)
        self.pr = torch.as_tensor(ds.projection_matrix).double()
        training = getattr(ds,'train_seed',20261207)
        if test_seed==training:
            raise ValueError('Independent initial states cannot reuse the training seed')
        initial = starts(training,26)[16:] if test_seed is None else starts(test_seed,10)
        self.paths = [integrate(a) for a in initial]
        self.length = tracks.size(1)
        values = (np.stack([p.y.T for p in self.paths])-self.stats[0])/self.stats[1]
        projected = torch.from_numpy(values)@self.pr.T
        torch.testing.assert_close(projected,tracks,rtol=2.e-6,atol=2.e-6)

    def curve(self,index,restart):
        j,t = divmod(index,self.length)
        path = self.paths[j]
        if not restart:
            return lambda s:path.sol(path.t[t]+.01*s)
        sub = self.solve(self.rhs,(0.,.01),path.y[:,t],method='DOP853',dense_output=True,
                         max_step=.001,rtol=1.e-12,atol=1.e-14)
        if not sub.success:
            raise ArithmeticError(sub.message)
        return lambda s:sub.sol(.01*s)

    def check(self,net,k,best,unit):
        for label,restart in [('dense',False),('restart',True)]:
            curves = [self.curve(best[key],restart) for key in ('first','second')]
            initial = np.array([best['u'],best['v']])
            row = evaluate(net,k,curves,initial,self.stats,self.pr,unit)
            best.update({label+'_'+key:value for key,value in row.items()})


@torch.no_grad()
def scan(models,tracks,unit,oracle=None):
    n = tracks.size(1)
    ref = None
    for arm,net in models:
        net = net.double().cpu()
        h = torch.cat([encode(net,x) for x in tracks.flatten(0,1).split(512)])
        mask = (margins(net,h)>0).unflatten(0,tracks.shape[:2])
        if ref is not None and not torch.equal(mask,ref):
            raise ValueError('Different candidate domains')
        if arm=='start':
            ref = mask
        for k in range(mask.shape[-1]):
            path,t = torch.where(mask[:,:-1,k]&mask[:,1:,k])
            row = intersections(net,k,h,tracks,path*n+t,unit)
            if oracle and row['hermite']:
                oracle.check(net,k,row,unit)
            yield dict(arm=arm,expert=k,tracks=digest(tracks),points=int(mask[:,:,k].sum()),**row)


def run(tag,seed,mode,data,extra=None):
    dest = OUT/tag/f'{mode}_{seed}_contacts.csv'
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True,parents=True)
    if mode in ('lorenz','lorenz_clean'):
        ds,x,*_ = prepare('lorenz',1)
        tracks = heldout(ds).double()
        unit = 1/float((x-x.mean(0)).square().sum(1).mean().sqrt())
        oracle = Lorenz(ds,tracks)
        if mode=='lorenz':
            models = [(a,network('joinSplit' if a in SPLIT else 'joinLorenz',mode,seed,a))
                      for a in ('start',*ARMS,*SPLIT)]
        else:
            import join_clean
            models = list(join_clean.models('joinClean',seed))
    else:
        import join_ks
        from join_ks_eval import fields
        models = []
        raw = join_ks.dataset(data)
        for a,net,_,_,center,scale in join_ks.models('joinKS',data,seed,mode,'cpu',extra=extra):
            if a=='calibrated':
                continue
            seq,_,_,factor = fields(raw,center,scale)
            models.append((a,net))
        tracks = seq.unsqueeze(0).double()
        unit = factor/np.sqrt(seq.size(1))
        oracle = None
    rows = []
    for r in scan(models,tracks,unit,oracle):
        rows.append(dict(mode=mode,seed=seed,**r))
        if r['expert']==0:
            print(mode,seed,r['arm'],r['segments'],r['chords'],r['hermite'],flush=True)
    table(dest,rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('--seed',required=True,type=int)
    p.add_argument('--mode',choices=('lorenz','lorenz_clean','diffusion','clean','v7'),required=True)
    p.add_argument('--data',type=Path)
    p.add_argument('--extra')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
