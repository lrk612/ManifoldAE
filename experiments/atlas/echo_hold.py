"""Independent starting points and an equal-overlap diagnostic, never a fit-time gate."""
import torch

from echo_edges import build
from echo_gate import fit,penalty
from echo_probe import (arguments,network,diagnose,account,slug,source,heldout,TEST,
                        digest,OUT,table)
from sector_split_eval import band

FRESH = 451190


def match(prior,scores):
    # Select a single threshold at the midpoint between adjacent runner-up margins.
    # This holds the number of overlapping points fixed, not the assignments.
    count = int((band(prior).sum(1)>1).sum())
    first,second = scores.topk(2,1).values.unbind(1)
    gap = (first-second).sort().values
    if not 0<count<len(gap) or not gap[count-1]<gap[count]:
        raise ValueError('Nonunique overlap cutoff')
    width = (gap[count-1]+gap[count])/2
    scaled = scores*(.5/width)
    if (not torch.equal(scaled.argmax(1),scores.argmax(1)) or
            int((band(scaled).sum(1)>1).sum())!=count):
        raise ValueError('Unmatched winner or overlap count')
    return scaled,float(width)


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,base):
    if name!='lorenz' or base!='refined':
        raise ValueError('Two-stage Lorenz only')
    folder = OUT/tag
    path = folder/(slug(name,data_seed,seed,mode,base)+'.csv')
    folder.mkdir(parents=True,exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    ds = source(name,data_seed)
    net,trial = network(name,data_seed,seed,mode,base)
    w,scale,r = fit(net,ds.high.contiguous().double())
    records = []
    for draw in (TEST,FRESH):
        x = heldout(ds,draw).flatten(0,1).double()
        prior,y,e,_,risk = diagnose(net,x,w,scale,r)
        scores = prior-penalty(risk)
        same,width = match(prior,scores)
        compare = build(x,10)
        u,v = account(x,y,prior,r)
        a,b = account(x,y,scores,r)
        for policy,new,tol in [('metric',scores,.5),('matched',same,width)]:
            stats = compare(e,prior,new)
            # Both policies report the *same* original predictions and gate.
            # The scaled logits are exclusively for checking overlap membership.
            records.append(dict(name=name,data_seed=data_seed,seed=seed,mode=mode,trial=trial,
                                test_seed=draw,arm=policy,width=tol,weight=digest(w),
                                observations=digest(x),before_soft=u,before_hard=v,
                                soft=a,hard=b,**stats))
    table(path,records)


if __name__=='__main__':
    torch.set_num_threads(1)
    run(**vars(arguments().parse_args()))
