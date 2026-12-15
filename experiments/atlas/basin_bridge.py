"""Match physical time intervals across unrelated gates and count alternative experts."""
import argparse
from itertools import combinations

import torch

from basin_fit import model,key
from basin_refine import refined
from basin_scan import source
from flow_test import heldout
from island_draw import TEST
from island_fit import model as original
from origin_fit import digest
from pilot import OUT
from report import table
from sector_split_eval import band,readout


def edges(scores,errors):
    # Within each trajectory only. For an unchanged winner the test reduces to
    # that expert's reconstruction of both endpoints.
    winner = scores.argmax(2)
    a,b = winner[:,:-1],winner[:,1:]
    worst = torch.maximum(errors[:,:-1],errors[:,1:])
    side = worst.gather(2,torch.stack((a,b),2))
    candidates = band(scores.flatten(0,1)).view_as(scores)
    shared = candidates[:,:-1]&candidates[:,1:]
    good = worst<=.05
    miss = side>.05
    ranks = torch.arange(errors.size(2))
    alternative = (a[:,:,None]!=ranks)&(b[:,:,None]!=ranks)
    own = errors.gather(2,winner[:,:,None]).squeeze(2)
    return dict(switch=a!=b,fail=miss.any(2),max_error=side.amax(2),
                owner_bad=torch.maximum(own[:,:-1],own[:,1:])>.05,src=a,dst=b,
                inside=shared.gather(2,torch.stack((a,b),2)).all(2),
                cross_count=good.sum(2),common_count=(good&shared).sum(2),
                other=(good&alternative).any(2),available=(good&shared&alternative).any(2))


def stratify(record,mask):
    use = mask&record['fail']
    counts = dict(intervals=int(mask.sum()),failed=int(use.sum()))
    for label in ('owner_bad','inside','other','available'):
        counts[label] = int((use&record[label]).sum())
    for prefix in ('cross','common'):
        n = record[prefix+'_count']
        for label,m in [('none',n==0),('one',n==1),('two',n>=2)]:
            counts[prefix+'_'+label] = int((use&m).sum())
    if mask.any():
        val = record['max_error'].masked_fill(~mask,-1.)
        i,j = divmod(int(val.argmax()),val.size(1))
        counts.update(path=i,index=j,src=int(record['src'][i,j]),dst=int(record['dst'][i,j]),
                      worst=float(val[i,j]))
    return counts


def compare(items):
    for i,j in combinations(items,2):
        a,b = items[i],items[j]
        s,t = a['switch'],b['switch']
        for scope,mask in [('all',torch.ones_like(s)),('union',s|t),('both',s&t),
                           ('left',s&~t),('right',t&~s),('neither',~s&~t)]:
            fixed = dict(left=i,right=j,scope=scope,
                         rescued=int((mask&a['fail']&~b['fail']).sum()),
                         damaged=int((mask&~a['fail']&b['fail']).sum()))
            for arm in (i,j):
                yield dict(**fixed,arm=arm,**stratify(items[arm],mask))


@torch.no_grad()
def run(tag,data_seed,seed,trial,mode):
    dest = OUT/tag/f'{data_seed}_{seed}_{mode}.csv'
    if dest.exists():
        raise FileExistsError(dest)
    ds = source('lorenz',data_seed)
    x = heldout(ds,TEST).double()
    radius = float((ds.high-ds.high.mean(0)).square().sum(1).mean().sqrt())
    def folder(root,t):
        return OUT/root/key('lorenz',data_seed,seed,mode,t)
    nets = dict(first=model(folder('basinFit',0),'lorenz'),
                stress=model(folder('basinFit',trial),'lorenz'),
                island=original('islandFit',data_seed,seed,mode,'island'),
                refined=refined(folder('basinRefine',trial),'lorenz'))
    items = {}
    for arm,net in nets.items():
        _,s,e,_ = readout(net.double(),x.flatten(0,1),1/radius)
        items[arm] = edges(s.unflatten(0,x.shape[:2]),e.unflatten(0,x.shape[:2]))
    meta = dict(data_seed=data_seed,seed=seed,phase=mode,tracks=digest(x),test_seed=TEST)
    dest.parent.mkdir(exist_ok=True,parents=True)
    table(dest,[dict(**meta,**r) for r in compare(items)])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('data_seed',type=int)
    p.add_argument('seed',type=int)
    p.add_argument('trial',type=int)
    p.add_argument('mode')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
