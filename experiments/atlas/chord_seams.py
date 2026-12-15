"""Audit sampled switch endpoints and visible Hermite ties on the same edges."""
import hashlib
import math

import torch

from chart_boundary import branches, locate, segments
from verify import encode


def chord(net,data,pair,radius):
    """Compare net change of F_i-F_j with its variation along eight subchords."""
    a,b = data[:2]
    d = b-a
    length = d.norm(dim=1)
    if (length<=0).any():
        raise ValueError('Degenerate chord')
    ends = torch.stack((a,b),1)
    direction = (d/length[:,None]).repeat_interleave(2,0)
    y,dy = branches(net,ends.flatten(0,1),pair.repeat_interleave(2,0),direction)
    # Keep expert order and direction fixed at both ends, even after switching.
    diff = (y[:,0]-y[:,1]).unflatten(0,(-1,2))
    grad = (dy[:,0]-dy[:,1]).unflatten(0,(-1,2))
    errors = (y.unflatten(0,(-1,2))-ends[:,:,None]).norm(dim=3)/radius
    t = torch.arange(1,8,dtype=a.dtype)/8
    points = a[:,None]+t[None,:,None]*d[:,None]
    mid = branches(net,points.flatten(0,1),pair.repeat_interleave(7,0))
    interior = (mid[:,0]-mid[:,1]).unflatten(0,(-1,7))
    path = torch.cat((diff[:,:1],interior,diff[:,1:]),1)
    variation = path.diff(dim=1).norm(dim=2).sum(1)/length
    secant = (diff[:,1]-diff[:,0]).norm(dim=1)/length
    # A lower bound on variation. A quiet endpoint secant alone is insufficient.
    measures = dict(both=errors.amax((1,2)),gap=diff.norm(dim=2).amax(1)/radius,
                    c1=grad.norm(dim=2).amax(1),secant=secant,variation=variation)
    return measures,errors,(grad[:,0]*grad[:,1]).sum(1)<0


def ties(net,data,pair,scores):
    """Use the same bracket and third-expert rejection as chart_boundary.probe."""
    n = len(pair)
    valid = torch.zeros(n,dtype=torch.bool)
    if n:
        p,v,valid,_ = locate(scores,data,pair,'hermite')
    values = {k:data[0].new_full((n,),float('nan'))
              for k in ('tie_side','tie_gap','velocity_gap','velocity_error')}
    if valid.any():
        p,v = p[valid],v[valid]
        y,dy = branches(net,p,pair[valid],v)
        values['tie_side'][valid] = (y-p[:,None]).norm(dim=2).amax(1)
        values['tie_gap'][valid] = (y[:,0]-y[:,1]).norm(dim=1)
        values['velocity_gap'][valid] = (dy[:,0]-dy[:,1]).norm(dim=1)
        values['velocity_error'][valid] = (dy-v[:,None]).norm(dim=2).amax(1)
    return valid,values


def summary(row,metrics,mask,ids,record):
    for k,w in metrics.items():
        selected = w[mask]
        if not torch.isfinite(selected).all():
            raise ArithmeticError('Invalid '+k)
        row[k+'_p95'] = float(selected.quantile(.95)) if len(selected) else ''
        row[k+'_max'] = float(selected.max()) if len(selected) else ''
    if mask.any():
        winner = int(torch.where(mask)[0][metrics[record][mask].argmax()])
    else:
        winner = None
    for k,v in ids.items():
        row[record+'_'+k] = int(v[winner]) if winner is not None else ''
    return winner


@torch.no_grad()
def partition(net,tracks,radius,edges):
    """One row per lineage and domain, including empty strata. CPU doubles only."""
    if tracks.device.type!='cpu' or tracks.dtype!=torch.double or not math.isfinite(radius) or radius<=0:
        raise ValueError('Expected double CPU tracks with positive radius')

    def scores(x):
        return net.moe.gate(encode(net,x))

    logits = torch.cat([scores(x) for x in tracks.flatten(0,1).split(512)]).unflatten(0,tracks.shape[:2])
    if not torch.isfinite(logits).all():
        raise ArithmeticError('Invalid gate scores')
    labels = logits.argmax(2)
    a,b = torch.where(labels[:,:-1]!=labels[:,1:])
    pair = torch.stack((labels[a,b],labels[a,b+1]),1)
    ids = dict(path=a,index=b,src=pair[:,0],dst=pair[:,1])
    if len(edges)!=len(a) or any([e[k] for e in edges]!=v.tolist() for k,v in ids.items()):
        raise ValueError('Switch identities differ from trajectory')
    parents = getattr(net.moe.gate,'parents',torch.arange(logits.size(2)))
    lineage = parents[pair]
    sibling = lineage[:,0]==lineage[:,1]
    locations = torch.cat((a[:,None],b[:,None],lineage),1)
    s = torch.stack((logits[a,b],logits[a,b+1]),1)
    margins = s.amax(2,keepdim=True)-s.gather(2,pair[:,None].expand(-1,2,-1))
    domain = margins<.5
    inside = domain.all((1,2))
    data = segments(tracks,a,b)
    if len(a):
        end,errors,opposed = chord(net,data,pair,radius)
    else:
        end = {k:tracks.new_empty(0) for k in ('both','gap','c1','secant','variation')}
        errors,opposed = tracks.new_empty(0,2,2),inside
    for k in ('both','gap','c1','transition_c1','across'):
        ref = tracks.new_tensor([e[k] for e in edges])
        if k in end:
            torch.testing.assert_close(end[k],ref,rtol=1.e-7,atol=1.e-9)
        end[k] = ref
    valid,tie = ties(net,data,pair,scores)
    for k in ('tie_gap','tie_side'):
        tie[k] /= radius
    fail = end['both']>.05
    bad = tie['tie_side']>.05
    variation = end['variation']
    flags = dict(fail=fail,valid=valid,interrupted=~valid,tie_fail=bad,
                 interrupted_fail=fail&~valid,endpoint_only=fail&valid&~bad,
                 tie_only=bad&~fail,both_failed=bad&fail,across_bad=end['across']>.05,
                 fail_inside=((errors>.05)&domain).any((1,2)),opposed=opposed,
                 cancelled=(variation>1.e-8)&(variation>2*end['secant']))
    rows = []
    all_edges = torch.ones_like(inside)
    for group,g in [('all',all_edges),('parent',~sibling),('child',sibling)]:
        for region,r in [('all',all_edges),('inside',inside),('outside',~inside)]:
            mask = g&r
            row = dict(group=group,domain=region,switches=int(mask.sum()))
            for k,flag in flags.items():
                row[k] = int((flag&mask).sum())
            # Match the original switches by parent identities, ignoring child IDs.
            row['switch_digest'] = hashlib.sha256(locations[mask].numpy().tobytes()).hexdigest() if mask.any() else ''
            worst = summary(row,end,mask,ids,'c1')
            summary(row,tie,mask&valid,ids,'velocity_gap')
            extra = dict(left_margin=margins[:,0,1],right_margin=margins[:,1,0],
                         secant=end['secant'],variation=variation,velocity_gap=tie['velocity_gap'],
                         tie_side=tie['tie_side'])
            for k,w in extra.items():
                row['c1_'+k] = float(w[worst]) if worst is not None and torch.isfinite(w[worst]) else ''
            rows.append(row)
    return rows
