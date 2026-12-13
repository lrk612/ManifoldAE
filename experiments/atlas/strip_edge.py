"""Count physical boundary components of each Möbius chart.

The boundary is ONE circle: X(u,+1/2) for 0 <= u < 4*pi. The second lap
is X(u-2*pi,-1/2). A uses closed logit inequalities, U strict ones. A
transverse crossing changes both sign and membership, so either convention
gives the same component count at its respective margin. Tangencies and
unresolved ties are inconclusive. These are float64 numerical enclosures
of ideal Softplus, without directed rounding.
"""
import argparse
import csv

import numpy as np
import torch

from domain import TAU, enclosure, logits
from certify import layers
from pilot import OUT, load
from topology import _surface


PERIOD = 2*TAU


def classify(model, centers, half, margin):
    """Return +2 inside, -2 outside, +/-1 possible directed crossing, 0 unknown."""
    cells = np.c_[centers,np.full_like(centers,np.pi)]
    # domain.enclosure uses v/(2*pi) for physical width. Restrict its
    # gradients to u at fixed width. No trajectory or vertex labels enter.
    _,s,_,grad,err = enclosure('mobius',cells,half,model)
    if not all(np.isfinite(x).all() for x in (s,grad,err)):
        raise FloatingPointError('Nonfinite gate enclosure')
    result = []
    for k in range(s.shape[1]):
        other = np.arange(s.shape[1])!=k
        value = s[:,k:k+1]-s[:,other]
        slope = grad[:,0,k:k+1]-grad[:,0,other]
        radius = err[:,0,k:k+1]+err[:,0,other]+1.e-11
        width = half*(abs(slope)+radius)+1.e-11
        for m in (0.,margin):
            # Each active wall is l_k + m - l_j = 0. At a multiple tie
            # every possible wall must cross in the same direction.
            near = value+m<=width
            rise = (~near | (slope>radius)).all(1)
            fall = (~near | (slope< -radius)).all(1)
            status = np.where(rise,1,np.where(fall,-1,0))
            status[~near.any(1)] = 2
            status[(value+m < -width).any(1)] = -2
            result.append(status)
    return np.array(result,dtype=np.int8)


def crossings(status):
    """Count possible walls cyclically, including roots exactly at cell ends."""
    uncertain = abs(status)<2
    if uncertain.all():
        return uncertain,[]
    # Opposite strict signs on touching closed cells are inconsistent.
    bad = status*np.roll(status,1)==-4
    bad = bad | np.roll(bad,-1)
    events = []
    for start in np.flatnonzero(uncertain & ~np.roll(uncertain,1)):
        end = start
        while uncertain[end%len(status)]:
            end += 1
        group = np.arange(start,end)%len(status)
        left,right = (start-1)%len(status),end%len(status)
        direction = int(status[start])
        # In this entire group any zero of the minimum would have to
        # change its sign in one direction. It can therefore occur at most
        # once. The strict signs on both sides decide existence.
        if not direction or np.any(status[group]!=direction):
            bad[group] = True
        elif status[left]!=status[right]:
            if status[right]==2*direction:
                events.append((left,right,direction))
            else:
                bad[group] = True
    return bad,events


def angles(model,centers,events,k,m):
    """Locate already counted crossings, for display only. Angles are radians."""
    if not events:
        return ''
    left,right,direction = np.array(events).T
    lo,hi = centers[left],centers[right]
    hi = np.where(hi<lo,hi+PERIOD,hi)
    for _ in range(40):
        mid = .5*(lo+hi)
        s = logits(model,_surface('mobius',mid,np.full_like(mid,.5)))
        value = s[:,k]+m-np.delete(s,k,axis=1).max(1)
        lo,hi = np.where(direction*value<0,mid,lo),np.where(direction*value<0,hi,mid)
    roots = (.5*(lo+hi))%PERIOD
    return ' '.join(f'{direction[i]:+d}@{roots[i]:.9f}' for i in roots.argsort())


def inspect(model,n=128,depth=12,margin=.5,cap=90000):
    if n<64 or depth<0 or cap<n or not np.isfinite(margin) or margin<=0:
        raise ValueError('Use n >= 64, depth >= 0, cap >= n, and a finite positive margin.')
    half = PERIOD/(2*n)
    current = (2*np.arange(n)+1)*half
    saved = None
    for level in range(depth+1):
        chunks = [classify(model,current[i:i+384],half,margin)
                  for i in range(0,len(current),384)]
        status = np.concatenate(chunks,axis=1)
        fresh = np.ones(len(current),bool)
        centers = current
        if saved is not None:
            old,labels = saved
            centers = np.r_[old,current]
            status = np.c_[labels,status]
            fresh = np.r_[np.zeros(len(old),bool),fresh]
            order = centers.argsort()
            centers,status,fresh = centers[order],status[:,order],fresh[order]
        audit = [crossings(row) for row in status]
        unresolved = np.logical_or.reduce([bad for bad,_ in audit])
        # A previously resolved cluster might join a newly unresolved one.
        # Revisit only the current depth's leaves. Coarser intervals never
        # get subdivided using the wrong width.
        split = unresolved & fresh
        if not split.any() or level==depth or len(centers)+int(split.sum())>cap:
            break
        saved = centers[~split],status[:,~split]
        half *= .5
        current = (centers[split,None]+half*np.array([-1,1])).ravel()
    for i,(bad,events) in enumerate(audit):
        k,m = i//2,margin if i%2 else 0.
        row = dict(name='mobius',expert=k,domain='U' if m else 'A',margin=m,
                   level=level,cells=len(centers),undecided=int(bad.sum()),
                   crossings=None,components=None,full=None,edge_pass=None,angles='')
        if not bad.any():
            if len(events)%2:
                raise ArithmeticError('Odd number of crossings on a closed boundary')
            full = int(not events and np.any(status[i]==2))
            count = len(events)//2+full
            row.update(crossings=len(events),components=count,full=full,
                       edge_pass=int(not full and count<=1),
                       angles=angles(model,centers,events,k,m))
        yield row


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tags',nargs='+')
    p.add_argument('--n',type=int,default=128)
    p.add_argument('--depth',type=int,default=12)
    p.add_argument('--margin',type=float,default=.5)
    p.add_argument('--cap',type=int,default=90000)
    args = p.parse_args()
    torch.set_num_threads(1)
    for tag in args.tags:
        net = load('mobius',tag).double().eval()
        rows = list(inspect(layers(net,'mobius'),args.n,args.depth,args.margin,args.cap))
        path = OUT/tag/f'strip_edge_mobius_{args.n}_{args.margin:g}.csv'
        with path.open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        for row in rows:
            print(tag,row,flush=True)
