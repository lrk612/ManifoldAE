"""Select the amount of rerouting on observed training failures before learning transport."""
import argparse
import math

import torch

from arc_gate import margin,risk
from arc_search import options,tracks
from connected_fit import inputs
from landing_check import locations,measure
from pilot import OUT
from receiver_fit import signature
from receiver_sites import archive
from report import table
from scale_fit import build
from segment_calibrate import attach,fit
from segment_route import restore
from verify import encode


def losses(net,paths,unit,points,labels):
    """Count both failed directions at an interrupted switch, never use a held-out split."""
    def scores(x):
        return torch.cat([net.moe.gate(encode(net,q)) for q in x.split(512)])
    data = dict(inside=0,switches=0,tie=0,tie_fail=0,shared=0,shared_fail=0)
    for path in paths:
        owner = scores(path.flatten(0,1)).argmax(1).view(path.shape[:2])
        data['switches'] += int((owner[:,:-1]!=owner[:,1:]).sum())
        for part,x,i,j in locations(net,path):
            r, = measure(dict(base=net),x,i,j,unit)
            data[part] += r['n']
            data[part+'_fail'] += r['all_fail']
    gap = margin(scores(points).view(len(labels),2,-1),labels).amin(1)
    data['inside'] = int((gap>0).sum())
    data['unresolved'] = 2*data['switches']-data['tie']
    return data,gap


def choose(rows):
    """One count per root and per failed directed contact. Resolve ties in input order."""
    for r in rows:
        r['cost'] = sum(r[k] for k in ('inside','tie_fail','shared_fail','unresolved'))
    return min(rows,key=lambda r:r['cost'])['tag']


def penalty(new,prior,labels):
    # Penalize entry of a previously inactive intersection. Protect the smaller margin.
    after = margin(new.view(len(labels),2,-1),labels).amin(1)
    return (after-prior.clamp_min(-.05)).relu().square().sum()


def guard(points,gap,labels):
    # Each score can move by at most 1.5; more distant inactive sites cannot enter.
    use = (gap<=0)&(gap>=-3.)
    def prepare(design):
        if not use.any():
            return lambda shift:0.
        data = design(points.view(-1,2,points.size(1))[use].flatten(0,1))
        before = gap[use].float()
        k = labels[use]
        def extra(shift):
            return 4.*penalty(data[1]+shift(data),before,k)/max(1,len(k))
        return extra
    return prepare


TAGS = ('selected','normal','guard')


def load(base,x,routes,folder):
    bank = restore(base,x,routes)
    state = torch.load(OUT/folder/'selected.pth',map_location='cpu',weights_only=True)
    if state['sources']!={k:signature(m,x) for k,m in bank.items()}:
        raise ValueError('Source model mismatch.')
    start = bank[state['source']]
    return dict(base=base,**{k:attach(base,start,state['params'][k]) for k in TAGS})


@torch.no_grad()
def train(cfg):
    if not cfg.train or cfg.sample:
        raise ValueError('Routing selection requires training sequences.')
    raw,_,x,scale,_,ds = inputs(cfg)
    base = build(raw,x,cfg.fit)['base'].double().eval()
    bank = restore(base,x,cfg.routes)
    unit = scale/math.sqrt(x.size(1))
    (_,v), = tracks(cfg,x,ds)
    packed,cache = archive(base,v,cfg.search,'train')
    points,_,labels = risk(base,packed,cache)
    paths = [q.double() for q in v]
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=False,parents=True)
    rows,terms = [],{}
    for tag,model in bank.items():
        record,terms[tag] = losses(model,paths,unit,points,labels)
        rows.append(dict(tag=tag,**record))
        print(rows[-1],flush=True)
    source = choose(rows)
    print('source',source,flush=True)
    table(folder/'selection.csv',rows)
    params,log = {},[]
    start = bank[source]
    d = start.moe.experts[0].encoder(encode(start,points[:2])).size(1)
    for tag in TAGS:
        extra = guard(points,terms[source],labels) if tag=='guard' else None
        state,info = fit(base,start,paths,unit,d=d if tag=='normal' else None,guard=extra)
        attach(base,start,state)
        params[tag] = tuple(q.cpu() for q in state)
        log.append(dict(tag=tag,source=source,**info))
        print(log[-1],flush=True)
    table(folder/'fit.csv',log)
    torch.save(dict(sources={k:signature(m,x) for k,m in bank.items()},source=source,
                    params=params),folder/'selected.pth')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--routes',required=True)
    p.add_argument('--search',required=True)
    train(options(p))
