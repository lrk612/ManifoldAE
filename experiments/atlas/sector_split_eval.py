"""Assess chart splits on unseen Lorenz tracks and fixed physical collision pairs."""
import argparse
import math

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from chart_boundary import probe
from cross_flow_eval import trajectory
from flow_test import heldout
from join_collision import Lorenz
from join_flow import summarize
from pilot import OUT, neighbors, prepare
from report import table
from sector_contact import contacts, roots, top
from sector_rescue import dense
from verify import encode

ARMS = ('difference','continue','spatial','residual')


def graph(x):
    j = neighbors(x,8).numpy().ravel()
    i = np.arange(len(x)).repeat(8)
    return csr_matrix((np.ones(len(j)),(i,j)),shape=(len(x),len(x)))


def components(adj,mask):
    # Restrict the fixed graph. Rebuilding 8NN inside a chart could join gaps.
    ids = np.flatnonzero(mask.numpy())
    count,labels = connected_components(adj[ids][:,ids],directed=False)
    return count,int(np.bincount(labels).max(initial=0))


def band(scores):
    return scores.amax(1,keepdim=True)-scores<.5


def check_gate(ref,scores,parent):
    n = ref.size(1)
    if (parent.shape!=(scores.size(1),) or not torch.equal(parent[:n],torch.arange(n))
            or (parent<0).any() or (parent>=n).any()):
        raise ValueError('Invalid chart lineage')
    merged = torch.stack([scores[:,parent==j].amax(1) for j in range(n)],1)
    torch.testing.assert_close(merged,ref,rtol=0.,atol=1.e-10)
    candidates = band(scores)
    cover = torch.stack([candidates[:,parent==j].any(1) for j in range(n)],1)
    if (not torch.equal(cover,band(ref)) or
            not torch.equal(parent[scores.argmax(1)],ref.argmax(1)) or
            not torch.equal(merged.topk(2).indices,ref.topk(2).indices)):
        raise ValueError('Parent candidates or ranks changed')
    return float((merged-ref).abs().max())


def readout(net,x,unit):
    batches = []
    for p in x.split(512):
        h = encode(net,p)
        s = net.moe.gate(h)
        f,g = net.moe.expert_outputs(h)
        y = net.autoencoder.decode(f.flatten(0,1)).unflatten(0,g.shape)
        if not torch.equal(s.argmax(1),g.argmax(1)) or not torch.isfinite(y).all():
            raise ValueError('Invalid expert predictions or probabilities')
        batches.append((h,s,(y-p[:,None]).norm(dim=2)*unit,
                        ((y*g[:,:,None]).sum(1)-p).norm(dim=1)*unit))
    return tuple(torch.cat(a) for a in zip(*batches))


def edge_counts(edges,parent,reference):
    old,child = {},[]
    for e in edges:
        a,b = int(parent[e['src']]),int(parent[e['dst']])
        if a==b:
            child.append(e['both']>.05)
        else:
            old[e['path'],e['index'],a,b] = e['both']>.05
    if reference is not None and old.keys()!=reference.keys():
        raise ValueError('Different parent handoffs')
    stats = dict(parent_switches=len(old),parent_fail=sum(old.values()),
                 child_switches=len(child),child_fail=sum(child))
    if reference is not None:
        stats.update(parent_rescued=sum(reference[k] and not v for k,v in old.items()),
                     parent_damaged=sum(not reference[k] and v for k,v in old.items()))
    return old,stats


def combine(by_chart,parent,only_top):
    # A segment pair may cross in two children. Count it once per parent.
    merged = {}
    for k,hits in enumerate(by_chart):
        for pair,r in hits.items():
            key = (int(parent[k]),*pair)
            if only_top and not r['both_top']:
                continue
            if key not in merged or r['distance']>merged[key]['distance']:
                merged[key] = r
    return merged


def paired(net,tracks,unit,parent,current,reference):
    row = {}
    for only_top,prefix in [(False,''),(True,'top_')]:
        found = combine(current,parent,only_top)
        base = combine(reference,torch.arange(len(reference)),only_top)
        old,now = base.keys(),found.keys()
        missing = old-now
        recovered = {}
        # Try old fractions in every descendant, even if a new chord screen
        # missed the window. These supplementary roots stay out of main counts.
        for k,p in enumerate(parent.tolist()):
            keys = [(a,b) for j,a,b in missing if j==p]
            if not keys:
                continue
            start = tracks.new_tensor([[base[p,a,b][c] for c in 'uv'] for a,b in keys])
            for pair,r in roots(net,k,tracks,torch.tensor(keys),start,unit):
                if not only_top or r['both_top']:
                    key = (p,*pair)
                    recovered[key] = max(recovered.get(key,0.),r['distance'])
        d = [r['distance'] for r in found.values()]
        row['top' if only_top else 'hermite'] = len(found)
        row.update({prefix+'kept':len(old&now),prefix+'lost':len(missing),prefix+'new':len(now-old),
                    prefix+'recovered':len(recovered),
                    prefix+'recovered_over10':sum(t>.10 for t in recovered.values()),
                    prefix+'recovered_max':max(recovered.values(),default=0.),
                    prefix+'distance':max(d,default=0.),
                    prefix+'over05':sum(t>.05 for t in d),prefix+'over10':sum(t>.10 for t in d)})
    return row


def physical(net,oracle,reference,unit):
    packets = []
    for j,hits in enumerate(reference):
        if top(hits):
            pts,dist,decoded = dense(net,j,oracle,top(hits),unit)
            packets.append((pts,torch.full((len(pts),),j),dist-decoded>.10))
    if not packets:
        return None,torch.empty(0,dtype=torch.long),torch.empty(0,dtype=torch.bool)
    return tuple(torch.cat(a) for a in zip(*packets))


def resolution(scores,errors,parent,owners,forced):
    winner = scores.argmax(1)
    retained = (parent[winner].view(-1,2)==owners[:,None]).all(1)
    if not retained.all():
        raise ValueError('Original winning parent lost a collision point')
    a,b = winner.view(-1,2).T
    shared = band(scores).view(len(a),2,len(parent)).all(1).any(1)
    accurate = (errors.gather(1,winner[:,None]).view(-1,2)<.05).all(1)
    flags = dict(original=retained,distinct=a!=b,accurate=accurate,rescued=(a!=b)&accurate,
                 shared=shared,isolated=(a!=b)&accurate&~shared)
    return {prefix+key:int((take&v).sum()) for key,v in flags.items()
            for prefix,take in [('',retained),('forced_',forced)]}


@torch.no_grad()
def run(tag,source,seed,test_seed=None,clean=False):
    from sector_split import load_model
    ds,x,*_ = prepare('lorenz',1)
    models = ((arm,load_model(source,seed,arm,clean=clean)) for arm in ARMS)
    audit(OUT/tag,seed,models,ds,x,test_seed)


@torch.no_grad()
def audit(dest,seed,models,ds,x,test_seed,partition=None,*,baseline='difference'):
    paths = [dest/f'lorenz_{seed}_{part}.csv' for part in ('split','charts')]
    if partition is not None:
        paths.append(dest/f'lorenz_{seed}_seams.csv')
    if any(p.exists() for p in paths):
        raise FileExistsError(paths)
    radius = float((x-x.mean(0)).square().sum(1).mean().sqrt())
    tracks = heldout(ds,test_seed).double()
    oracle = Lorenz(ds,tracks,test_seed)
    pts = tracks.flatten(0,1)
    adj = graph(pts)
    records,charts,seams = [],[],[]
    old_edges = None
    for arm,network in models:
        if (old_edges is None)!=(arm==baseline):
            raise ValueError('Start with one unsplit reference')
        net = network.cpu().double().eval()
        h,scores,err,soft = readout(net,pts,1/radius)
        parent = getattr(net.moe.gate,'parents',torch.arange(scores.size(1)))
        if arm==baseline:
            base = scores
        delta = check_gate(base,scores,parent)
        owner = scores.argmax(1)
        mask = band(scores)
        hard = err.gather(1,owner[:,None]).flatten()
        summary,edges = trajectory(net,tracks,radius)
        tie, = [r for r in probe({'base':net},tracks,math.sqrt(pts.size(1))/radius)
                if r['policy']=='hermite']
        tie.pop('tag')
        row = summarize(seed,arm,tracks,summary,edges,tie,edges)
        if partition is not None:
            groups = partition(net,tracks,radius,edges)
            all_edges, = [r for r in groups if r['group']==r['domain']=='all']
            for field in ('switches','fail','valid','tie_fail','across_bad'):
                if all_edges[field]!=row[field]:
                    raise ValueError((arm,field))
            seams.extend(dict(seed=seed,arm=arm,**r) for r in groups)
        for key in ('rescued','damaged','persistent'):
            row.pop(key)
        parent_edges,counts = edge_counts(edges,parent,old_edges)
        if old_edges is None:
            old_edges = parent_edges
        if row['fail']!=counts['parent_fail']+counts['child_fail'] or int((hard>.05).sum())!=row['failed']:
            raise ValueError('Inconsistent failures')
        row.update(k=len(parent),active=len(owner.unique()),frames=len(pts),parent_delta=delta,
                   hard_ok=float((hard<=.05).double().mean()),soft_ok=float((soft<=.05).double().mean()),
                   points=int(mask.sum()),overlap=int((mask.sum(1)>1).sum()),
                   covered=int((mask&(err<=.05)).any(1).sum()),
                   double_ok=int(((mask&(err<=.05)).sum(1)>1).sum()),**counts)
        current = []
        for k,p in enumerate(parent.tolist()):
            domain = mask[:,k].reshape(tracks.shape[:2])
            t,i = torch.where(domain[:,:-1]&domain[:,1:])
            stats,hits = contacts(net,k,h,tracks,t*tracks.size(1)+i,1/radius,oracle=oracle)
            # Pairing is meaningful after collapsing siblings, not per chart.
            for key in list(stats):
                if key.startswith('source_') or key.removeprefix('top_') in ('kept','new','lost','recovered'):
                    stats.pop(key)
            current.append(hits)
            nc,largest = components(adj,mask[:,k])
            na,main = components(adj,owner==k)
            charts.append(dict(seed=seed,arm=arm,expert=k,parent=p,points=int(domain.sum()),
                               components=nc,largest=largest,owners=int((owner==k).sum()),
                               owner_components=na,owner_largest=main,**stats))
        if arm==baseline:
            reference = current
            original,owners,forced = physical(net,oracle,reference,1/radius)
        row.update(paired(net,tracks,1/radius,parent,current,reference))
        if len(owners):
            _,logits,errors,_ = readout(net,original.flatten(0,1),1/radius)
        else:
            logits,errors = scores[:0],err[:0]
        row.update(resolution(logits,errors,parent,owners,forced))
        print(seed,arm,row['switches'],row['fail'],row['top'],row['rescued'],flush=True)
        records.append(row)
    dest.mkdir(exist_ok=True,parents=True)
    table(paths[0],records)
    table(paths[1],charts)
    if partition is not None:
        table(paths[2],seams)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('source')
    p.add_argument('--seed',required=True,type=int)
    p.add_argument('--test-seed',type=int)
    p.add_argument('--clean',action='store_true')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
