"""Rank equal-K training covers by global stress or local inverse ambiguity."""
import argparse

import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
import torch

from chord_base import dataset,global_ck
from origin_charts import read
from origin_fit import BottleneckNet,digest
from pilot import OUT,SYSTEMS,prepare,smooth
from prior import graph,centers,embedding
from report import table

MODES = ('diffusion','clean')
ARMS = ('first','stress','local','probe')


def source(name,data_seed):
    if name=='lorenz':
        return dataset(data_seed)
    ds,ds_x,ds_y,*_ = prepare(name,data_seed)
    ds.high,ds.low = ds_x,ds_y
    return ds


def checkpoint(name,data_seed,seed,mode):
    if name=='lorenz':
        return global_ck('chordFit',data_seed,seed,mode)
    return read('originP1',name,mode,seed,data_seed)


@torch.no_grad()
def features(x,ck):
    if digest(x)!=ck['meta']['observations']:
        raise ValueError('Changed observations')
    encoder = smooth(BottleneckNet(64),18.)
    encoder.load_state_dict(ck['model'])
    return encoder.eval().encode(.99*x,x.new_full((len(x),1),.99)).double().numpy()


def probe(h,z):
    """Leave-one-out affine predictions of the local MDS teacher from Phase 1 h."""
    a = h-h.mean(0)
    a = a/max(np.linalg.norm(a),1.e-12)
    u,s,_ = np.linalg.svd(a,full_matrices=False)
    gain = s**2/(s**2+1.e-4)
    # Intercept is unpenalized. One fixed penalty per chart for all deletions.
    fit = z.mean(0)+(u*gain)@(u.T@z)
    leverage = 1/len(z)+(u**2)@gain
    return z-(z-fit)/np.maximum(1-leverage[:,None],1.e-8)


def risk(x,z):
    """RMS of the worst 5% four-neighbor radii in x, with neighbors found in z."""
    j = cKDTree(z).query(z,k=5)[1]
    # Keep the four closest distinct indices even if there are ties at zero.
    j = np.take_along_axis(j,np.argsort(j==np.arange(len(x))[:,None],kind='stable')[:,:4],axis=1)
    gap = ((x[:,None]-x[j])**2).sum(2).max(1)
    count = int(np.ceil(.05*len(x)))
    return float(np.sqrt(np.partition(gap,-count)[-count:].mean()))


def inspect(x,h,d,adj,dist,anchors):
    best = dist.min(1)
    gap = (dist-best[:,None])/max(np.quantile(best,.90),1.e-12)
    radius = np.sqrt(((x-x.mean(0))**2).sum(1).mean())
    result = []
    for j,c in enumerate(anchors):
        ids = np.flatnonzero(gap[:,j]<1/3)
        base = dict(expert=j,anchor=int(c),members=len(ids),owners=int((dist.argmin(1)==j).sum()))
        if len(ids)<max(5,2*d+2):
            result.append(dict(**base,valid=0))
            continue
        points,z = embedding(adj,ids,c,d)
        if len(points)!=len(ids):
            result.append(dict(**base,valid=0))
            continue
        # Match cover.stress with the same 64 landmarks, sharing a single MDS fit.
        subset = np.linspace(0,len(ids)-1,min(64,len(ids))).astype(int)
        geo = dijkstra(adj[ids][:,ids],indices=subset)[:,subset]
        est = cdist(z[subset],z[subset])
        alpha = (geo*est).sum()/max(1.e-12,(est**2).sum())
        stress = float(np.linalg.norm(geo-alpha*est)/np.linalg.norm(geo))
        p = x[ids].astype(np.float64)/radius
        values = {m:risk(p,probe(v[ids],z)) for m,v in h.items()}
        result.append(dict(**base,valid=1,stress=stress,local=risk(p,z),**values))
    return result


def winners(records,mode):
    complete = [r for r in records if int(r['valid'])]
    if mode not in MODES or not complete or not int(records[0]['valid']):
        raise ValueError('Incomplete first cover or invalid mode')
    def best(field):
        return int(min(complete,key=lambda r:(float(r[field]),int(r['trial'])))['trial'])
    return dict(first=0,stress=best('stress'),local=best('local'),probe=best(mode))


def run(tag,name,data_seed,seed,k,trials=8):
    folder = OUT/tag/f'{name}_{data_seed}_{seed}'
    folder.mkdir(exist_ok=False,parents=True)
    data = source(name,data_seed).high.contiguous()
    h = {m:features(data,checkpoint(name,data_seed,seed,m)) for m in MODES}
    x = data.numpy()
    adj,_ = graph(x,40)
    d = SYSTEMS[name][0]
    records,charts = [],[]
    for trial in range(trials):
        start = seed+100*trial
        dist,anchors = centers(x,adj,k,start,False)
        rows = inspect(x,h,d,adj,dist,anchors)
        common = dict(name=name,data_seed=data_seed,seed=seed,k=k,trial=trial,start=start)
        charts.extend(dict(**common,**r) for r in rows)
        ok = all(r['valid'] for r in rows)
        values = {f:max(r[f] for r in rows) if ok else '' for f in ('stress','local',*MODES)}
        records.append(dict(**common,observations=digest(data),valid=int(ok),
                            anchors=' '.join(map(str,anchors)),**values))
        print(common,values,flush=True)
    for m in MODES:
        print(m,winners(records,m),flush=True)
    table(folder/'scores.csv',records)
    table(folder/'charts.csv',charts)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('name')
    p.add_argument('data_seed',type=int)
    p.add_argument('seed',type=int)
    p.add_argument('k',type=int)
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
