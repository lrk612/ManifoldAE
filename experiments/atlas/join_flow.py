"""Compare inverse maps on the same Lorenz switches and Hermite ties."""
import argparse
import math

import torch

from chart_boundary import probe
from cross_flow_eval import trajectory
from flow_test import heldout
from origin_fit import digest
from pilot import HERE, OUT, prepare
from report import rows, table

LOCATION = ('path','index','src','dst')


def compare(original,edges):
    """Pair switches by trajectory, time and directed expert pair."""
    def locations(batch):
        return [tuple(e[k] for k in LOCATION) for e in batch]
    if not original or locations(original)!=locations(edges):
        raise ValueError('Different or empty switch sequences')
    old = [e['both']>.05 for e in original]
    new = [e['both']>.05 for e in edges]
    return dict(rescued=sum(a and not b for a,b in zip(old,new)),
                damaged=sum(b and not a for a,b in zip(old,new)),
                persistent=sum(a and b for a,b in zip(old,new)))


def summarize(seed,arm,tracks,summary,edges,hermite,original):
    stats = compare(original,edges)
    if (len(edges)!=hermite['switches'] or
            stats['persistent']+stats['damaged']!=hermite['fail']):
        raise ValueError('Inconsistent endpoint failures')
    result = dict(seed=seed,arm=arm,tracks=digest(tracks),
                  failed=sum(r['hard_bad'] for r in summary),
                  hard_max=max(r['hard_max'] for r in summary),**hermite,**stats)
    for mode in ('hard','soft'):
        result[mode] = math.sqrt(sum(r[mode]**2 for r in summary)/len(summary))
    for k in ('gap','c1','identity','both','transition_c1','across'):
        vals = torch.tensor([r[k] for r in edges],dtype=torch.double)
        if not torch.isfinite(vals).all():
            raise ValueError(f'Nonfinite {k}')
        result[k+'_p95'] = float(vals.quantile(.95))
        result[k+'_max'] = float(vals.max())
        if k in ('both','c1','transition_c1','across'):
            worst = edges[int(vals.argmax())]
            prefix = '' if k=='both' else k+'_'
            result.update({prefix+key:worst[key] for key in LOCATION})
    result['across_bad'] = sum(r['across']>.05 for r in edges)
    return result


def verify_start(record):
    base, = [r for r in rows(HERE/'results'/'ability_bridge.csv')
             if r['arm']=='start' and int(r['seed'])==record['seed']]
    for k,v in record.items():
        if k not in base:
            continue
        if isinstance(v,float):
            same = math.isclose(v,float(base[k]),rel_tol=1.e-8,abs_tol=1.e-10)
        else:
            same = str(v)==base[k]
        if not same:
            raise ValueError(f'Lorenz start mismatch for {k}: {v} vs {base[k]}')


@torch.no_grad()
def evaluate(tag,source,seed,arms):
    from join_train import network
    dest = OUT/tag/f'lorenz_{seed}_flow.csv'
    if dest.exists():
        raise FileExistsError(dest)
    if not arms or 'base' in arms or len(set(arms))!=len(arms):
        raise ValueError('Supply distinct arms, using start for the reference')
    ds,x,*_ = prepare('lorenz',1)
    radius = float((x-x.mean(0)).square().sum(1).mean().sqrt())
    tracks = heldout(ds).double()
    models = {'base':network(source,'lorenz',seed,'start').double().eval()}
    frozen = models['base'].state_dict()
    for arm in arms:
        if arm=='start':
            continue
        net = network(source,'lorenz',seed,arm).double().eval()
        for k,v in net.state_dict().items():
            if k.startswith(('moe.gate.','autoencoder.encoder.','autoencoder.time_embed.')):
                if not torch.equal(v,frozen[k]):
                    raise ValueError(f'Changed routing parameters: {k}')
        models[arm] = net
    # Locate the roots once. Each model also recomputes its own switch sequence.
    results = {}
    for tie in probe(models,tracks,math.sqrt(x.size(1))/radius):
        if tie['policy']!='hermite':
            continue
        key = tie.pop('tag')
        arm = 'start' if key=='base' else key
        summary,edges = trajectory(models[key],tracks,radius)
        if arm=='start':
            original = edges
        r = summarize(seed,arm,tracks,summary,edges,tie,original)
        if arm=='start':
            verify_start(r)
        results[arm] = r
        print(arm,r['fail'],r['tie_fail'],r['c1_p95'],r['hard'],r['soft'],flush=True)
    dest.parent.mkdir(exist_ok=True,parents=True)
    table(dest,[results[arm] for arm in arms])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('source')
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--arms',nargs='+',required=True)
    torch.set_num_threads(1)
    evaluate(**vars(p.parse_args()))
