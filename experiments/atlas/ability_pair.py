"""Count missing pairs at the locations of the new switches. Offline only."""
import argparse
import torch

from ability_fit import ARMS, weights
from ability_flow import ROOTS, observe
from chart_boundary import locate, segments
from cross_derivative import feature
from flow_test import heldout
from pilot import OUT, prepare
from report import table


def count(error,pair,subset,tol=.05):
    """error[i,k] is the worst error of expert k at the site(s) under test."""
    ok = error<=tol
    bad = ~ok.gather(1,pair).all(1)
    n = ok.sum(1)
    total = int(subset.sum())
    fail = subset & bad
    return dict(total=total,fail=int(fail.sum()),none=int((fail & (n==0)).sum()),
                one=int((fail & (n==1)).sum()),multiple=int((fail & (n>=2)).sum()))


@torch.no_grad()
def run(tag,seed):
    path = OUT/tag/f'lorenz_{seed}_pairs.csv'
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    ds,x,*_ = prepare('lorenz',1)
    radius = float((x-x.mean(0)).square().sum(1).mean().sqrt())
    tracks = heldout(ds).double()
    shape = tracks.shape[:2]
    original = weights('original','start',seed,'lorenz').double()
    h,old,err = observe(original,tracks.flatten(0,1),radius)
    prior = old.argmax(1).unflatten(0,shape)
    err = err.unflatten(0,shape)
    rows = []
    for root,arm in [('original','start')]+[(r,a) for r in ROOTS for a in ARMS]:
        net = weights(root,arm,seed,'lorenz').double()
        def scores(p):
            return net.moe.gate(feature(net,p))
        labels = net.moe.gate(h).argmax(1).unflatten(0,shape)
        a,b = torch.where(labels[:,1:]!=labels[:,:-1])
        new = prior[a,b]==prior[a,b+1]
        pair = torch.stack((labels[a,b],labels[a,b+1]),1)
        ends = torch.maximum(err[a,b],err[a,b+1])
        valid = torch.zeros_like(new)
        if len(pair):
            points,_,valid,_ = locate(scores,segments(tracks,a,b),pair,'hermite')
        tie = torch.zeros_like(ends)
        if valid.any():
            tie[valid] = observe(net,points[valid],radius)[2]
        for group,mask in [('added',new),('kept',~new)]:
            for site,cost,subset in [('endpoints',ends,mask),('tie',tie,mask & valid)]:
                rows.append(dict(seed=seed,root=root,arm=arm,group=group,site=site,
                                 **count(cost,pair,subset)))
    table(path,rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('--seed',required=True,type=int)
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.tag,args.seed)
