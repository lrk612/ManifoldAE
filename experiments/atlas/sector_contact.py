"""Paired, fixed-domain Lorenz chart intersections. Evaluation only."""
import argparse

import torch

from chart_boundary import segments
from crossing_probe import refine
from flow_test import heldout
from join_collision import Lorenz, brackets
from join_train import network
from origin_fit import digest
from pilot import OUT, prepare
from report import table
from spatial_fit import margins
from verify import encode


def roots(net,k,tracks,pairs,start,unit):
    """Refine chord seeds or previous roots on the same two time intervals."""
    n = tracks.size(1)
    layer = net.moe.experts[k].encoder
    def code(x):
        return layer(encode(net,x))
    for idx,s in zip(pairs.split(512),start.split(512)):
        flat = idx.flatten()
        data = segments(tracks,flat//n,flat%n)
        x,t,ok,gap = refine(code,data,s,'hermite')
        h = encode(net,x)
        member = (margins(net,h)[:,k]>0).view(-1,2).all(1)
        owner = (net.moe.gate(h).argmax(1)==k).view(-1,2).all(1)
        distance = (x[::2]-x[1::2]).norm(dim=1)*unit
        for j in torch.where(ok & member & (distance>1.e-5))[0].tolist():
            i1,i2 = idx[j].tolist()
            yield (i1,i2),dict(first=i1,second=i2,u=float(t[j,0]),v=float(t[j,1]),
                               code_gap=float(gap[j]),distance=float(distance[j]),both_top=int(owner[j]))


def compare(current,ref):
    """Differences in detected interval pairs, not identities of continuous roots."""
    stats = {}
    for prefix,hits in [('',current),('top_',top(current))]:
        old = top(ref) if prefix else ref
        lengths = [r['distance'] for r in hits.values()]
        stats.update({prefix+'kept':len(hits.keys() & old.keys()),
                      prefix+'new':len(hits.keys() - old.keys()),
                      prefix+'lost':len(old.keys() - hits.keys()),
                      prefix+'over05':sum(d>.05 for d in lengths),
                      prefix+'over10':sum(d>.10 for d in lengths)})
        if hits:
            stats.update({prefix+key:value for key,value in worst(hits).items()})
    return stats


def top(hits):
    return {key:r for key,r in hits.items() if r['both_top']}


def worst(hits):
    return max(hits.values(),key=lambda r:r['distance'])


def confirm(oracle,net,k,case,unit):
    # The local integration restarts at the same left endpoint as the dense solution.
    row = case.copy()
    oracle.check(net,k,row,unit)
    row['confirmed'] = int(all(row[p+'_valid'] and row[p+'_both_top'] for p in ('dense','restart'))
                           and all(abs(row['dense_'+j]-row['restart_'+j])<1.e-5 for j in 'uv'))
    return row


def contacts(net,k,h,tracks,ids,unit,ref=None,oracle=None):
    z = net.moe.experts[k].encoder(h)
    hits,chords = {},0
    for pair,s in brackets(ids,z,tracks.size(1)):
        chords += len(pair)
        hits.update(roots(net,k,tracks,pair,s,unit))
    if ref is None:
        ref = hits
    adjacent = int((ids.diff()==1).sum())
    row = dict(segments=len(ids),pairs=len(ids)*(len(ids)-1)//2-adjacent,chords=chords,
               hermite=len(hits),top=len(top(hits)),**compare(hits,ref))
    # A changed chord screen can miss a still-intersecting curved segment pair.
    # Try the old fractions separately, without changing the main count.
    missed = [r for key,r in ref.items() if key not in hits]
    extra = {}
    if missed:
        pair = ids.new_tensor([(r['first'],r['second']) for r in missed])
        fractions = h.new_tensor([(r['u'],r['v']) for r in missed])
        extra = dict(roots(net,k,tracks,pair,fractions,unit))
    row.update(recovered=len(extra),top_recovered=len(top(extra).keys() & top(ref).keys()),
               confirmed=0,source_confirmed=0)
    if oracle:
        current,original = top(hits),top(ref)
        if current:
            check = confirm(oracle,net,k,worst(current),unit)
            row.update({key:v for key,v in check.items() if key.startswith(('dense_','restart_','confirmed'))})
        if original:
            source = confirm(oracle,net,k,worst(original),unit) if hits is not ref else check
            row.update({'source_'+key:v for key,v in source.items() if key in
                        ('first','second','confirmed','restart_distance','restart_valid','dense_valid',
                         'restart_both_top','dense_both_top','restart_u','restart_v')})
    return row,hits


@torch.no_grad()
def scan(models,tracks,unit,oracle=None):
    ref = {}
    fingerprint = digest(tracks)
    for i,(arm,net) in enumerate(models):
        if i==0 and arm!='difference':
            raise ValueError('Expected difference as the first arm')
        net = net.double().cpu().eval()
        h = torch.cat([encode(net,x) for x in tracks.flatten(0,1).split(512)])
        logits = net.moe.gate(h)
        if i==0:
            scores = logits
        elif not torch.equal(logits,scores):
            raise ValueError('Gate scores changed')
        mask = (margins(net,h)>0).unflatten(0,tracks.shape[:2])
        for k in range(mask.size(-1)):
            path,t = torch.where(mask[:,:-1,k]&mask[:,1:,k])
            row,hits = contacts(net,k,h,tracks,path*tracks.size(1)+t,unit,ref.get(k),oracle)
            if i==0:
                ref[k] = hits
            yield dict(arm=arm,expert=k,tracks=fingerprint,points=int(mask[:,:,k].sum()),**row)


def run(tag,source,seed,arms):
    dest = OUT/tag/f'lorenz_{seed}_contacts.csv'
    if dest.exists():
        raise FileExistsError(dest)
    if not arms or arms[0]!='difference' or len(set(arms))!=len(arms):
        raise ValueError('Supply distinct arms beginning with difference')
    ds,x,*_ = prepare('lorenz',1)
    tracks = heldout(ds).double()
    unit = 1/float((x-x.mean(0)).square().sum(1).mean().sqrt())
    oracle = Lorenz(ds,tracks)
    models = ((a,network('joinSplit' if a=='difference' else source,'lorenz',seed,a)) for a in arms)
    records = []
    for r in scan(models,tracks,unit,oracle):
        records.append(dict(seed=seed,**r))
        if r['expert']==0:
            print(seed,r['arm'],r['hermite'],r['top'],flush=True)
    dest.parent.mkdir(exist_ok=True,parents=True)
    table(dest,records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('source')
    p.add_argument('--seed',required=True,type=int)
    p.add_argument('--arms',nargs='+',required=True)
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
