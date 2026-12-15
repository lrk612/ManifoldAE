"""Test learned gates on held-out Lorenz tracks, without rerouting at evaluation."""
import argparse
import math
import torch

from ability_edges import audit
from ability_fit import ARMS, weights
from chart_boundary import probe
from cross_derivative import feature
from cross_flow_eval import trajectory
from flow_test import heldout
from graph_limit import limits, trajectory as temporal
from origin_fit import digest
from pilot import OUT, prepare
from report import table

ROOTS = ('abilityFit','abilityStrict')


def matched_margin(before,after):
    """Fix the number of nonwinner assignments on the training set, up to ties."""
    def gaps(score):
        return (score.amax(1,keepdim=True)-score).sort(1).values[:,1:].flatten()
    n = int((gaps(before)<=.5).sum())
    g = gaps(after).sort().values
    if not n:
        return 0.
    if n==len(g):
        return float(g[-1])
    return float((g[n-1]+g[n])*.5)


def coverage(score,err,width):
    mask = score>=score.amax(1,keepdim=True)-width
    bad = mask & (err>.05)
    return dict(width=width,extra=int(mask.sum())-len(mask),bad=int(bad.sum()),
                uncovered=int((~(mask & (err<=.05)).any(1)).sum()),
                double=int((mask.sum(1)>1).sum()),double_ok=int(((mask & ~bad).sum(1)>1).sum()),
                worst=float(err[mask].max()))


@torch.no_grad()
def observe(net,x,radius):
    blocks = []
    for p in x.split(512):
        h = feature(net,p)
        f,g = net.moe.expert_outputs(h)
        y = net.autoencoder.decode(f.flatten(0,1)).unflatten(0,g.shape)
        blocks.append((h,net.moe.gate(h),(y-p[:,None]).norm(dim=2)/radius))
    return [torch.cat(col) for col in zip(*blocks)]


def fragments(points):
    # Undirected observation-neighbor graphs. These are finite sample diagnostics.
    from scipy.spatial import cKDTree
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    import numpy as np
    links = cKDTree(points.numpy()).query(points.numpy(),k=41)[1][:,1:]
    graphs = {}
    for k in (8,40):
        i,j = np.arange(len(points)).repeat(k),links[:,:k].reshape(-1)
        graphs[k] = csr_matrix((np.ones(len(i)),(i,j)),shape=(len(points),)*2)
    def count(scores):
        winner = scores.argmax(1)
        values = {}
        for kind,mask in [('owner',scores==scores.amax(1,keepdim=True)),
                          ('support',scores>=scores.amax(1,keepdim=True)-.5)]:
            if kind=='owner':
                mask = torch.nn.functional.one_hot(winner,scores.shape[1]).bool()
            values[kind+'_active'] = int(mask.any(0).sum())
            for k,graph in graphs.items():
                total = tail = 0
                for group in mask.T:
                    ids = group.numpy().nonzero()[0]
                    if not len(ids):
                        continue
                    n,labels = connected_components(graph[ids][:,ids],directed=False)
                    total += n
                    tail += len(ids)-np.bincount(labels).max()
                values[f'{kind}_parts{k}'] = total
                values[f'{kind}_tail{k}'] = int(tail)
        return values
    return count


@torch.no_grad()
def run(tag,seed,roots=ROOTS,arms=ARMS):
    folder = OUT/tag
    folder.mkdir(exist_ok=True,parents=True)
    def dest(key):
        return folder/f'lorenz_{seed}_{key}.csv'
    data = {k:[] for k in ('frames','tracks','boundary','edge','width')}
    if any(dest(k).exists() for k in data):
        raise FileExistsError(folder)
    ds,x,*_ = prepare('lorenz',1)
    radius = float((x-x.mean(0)).square().sum(1).mean().sqrt())
    tracks = heldout(ds).double()
    pts,indices = temporal(tracks)
    net = weights('original','start',seed,'lorenz').double()
    h,prior,err = observe(net,pts,radius)
    ht,train,_ = observe(net,x.double(),radius)
    parts = fragments(pts)
    shape = tracks.shape[:2]
    for root,arm in [('original','start')]+[(r,a) for r in roots for a in arms]:
        model = weights(root,arm,seed,'lorenz').double()
        for k,v in model.state_dict().items():
            if not k.startswith('moe.gate.') and not torch.equal(v,net.state_dict()[k]):
                raise ValueError(k)
        meta = dict(seed=seed,root=root,arm=arm,tracks=digest(tracks),radius=radius)
        now = model.moe.gate(h)
        trained = model.moe.gate(ht)
        for policy,width in [('raw',.5),('matched',matched_margin(train,trained))]:
            extra = int((trained>=trained.amax(1,keepdim=True)-width).sum())-len(x)
            data['width'].append(dict(**meta,policy=policy,train_extra=extra,**coverage(now,err,width)))
        row = audit(*(t.unflatten(0,shape) for t in (prior,now,err)))
        bound = limits(err,now.argmax(1),indices)
        bound.pop('edges')
        data['frames'].append(dict(**meta,**row,**bound,**parts(now)))
        rows,edges = trajectory(model,tracks,radius)
        if len(edges)!=row['switches'] or sum(r['hard_bad'] for r in rows)!=row['new_failed']:
            raise ValueError('Mismatched trajectory audit')
        data['tracks'].extend(dict(**meta,**r) for r in rows)
        if not edges:
            print(root,arm,'no switches',flush=True)
            continue
        stats = dict(**meta,switches=len(edges),across_ok=sum(r['across']<=.05 for r in edges))
        for key in ('gap','both','c1','identity','across','transition_c1'):
            worst = max(edges,key=lambda r:r[key])
            values = torch.tensor([r[key] for r in edges],dtype=torch.double)
            stats[key+'_p95'] = float(values.quantile(.95))
            stats[key+'_max'] = worst[key]
            for col in ('path','index','src','dst'):
                stats[key+'_'+col] = worst[col]
        data['edge'].append(stats)
        # Locate the new gate's own ties. Reusing the old gate's roots biases this test.
        for tie in probe({'base':model},tracks,math.sqrt(x.size(1))/radius):
            tie.pop('tag')
            if tie['failed_owner']!=row['failed_owner'] or tie['fail']!=len(edges)-row['both_ok']:
                raise ValueError('Mismatched endpoint audit')
            data['boundary'].append(dict(**meta,**tie))
        print(root,arm,row['new_failed'],row['switches'],row['failed_owner'],tie['tie_fail'],flush=True)
    for k,batch in data.items():
        table(dest(k),batch)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('--seed',type=int,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.tag,args.seed)
