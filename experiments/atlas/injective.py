"""Check global chart injectivity by separating parameter cells in latent space.

The enclosure is numerical (float64, no outward rounding) and refers to the
mathematical Softplus network. A nonempty final queue is inconclusive.
"""
import argparse
import csv
import time

import numpy as np
import shapely
import torch
from certify import layers, frame, hidden, output, select, sv2
from pilot import load, OUT


def bounds(name, cells, h, model, margin, expanded):
    common, gate, experts = model
    x, Q, r = frame(name, cells, h)
    if expanded:
        # The chord lies in the convex displacement enclosure. In the centered
        # tangent frame its normal/tangent ratio is at most tan(r) on a sphere.
        # Other surfaces have orthogonal parameter directions. Along a straight
        # parameter segment each signed component speed keeps its sign. If the
        # frame differs by <=w in Frobenius norm, integrating gives a normal part
        # <=w*||a|| and tangent part >=(1-w)*||a||, for a the integrated speeds.
        if name=='sphere':
            r[:,0] = np.sqrt(2)*h
            r[:,1] = .5*r[:,0]**2
            cone = np.tan(r[:,0])
        else:
            w = np.full(len(x),np.sqrt(3)*h) if name=='torus' else r[:,2]
            if np.any(w>=1):
                raise ValueError('Increase initial resolution')
            cone = w/(1-w)
        # output() adds cone times the upper bound of the normal derivative.
        r[:,2],r[:,3] = cone,0.
    state = x, np.zeros_like(x), Q, np.zeros_like(Q), r, []
    for layer in common:
        state = hidden(state,layer)
    s,ds,_,_ = output(hidden(state,gate[0]),gate[1],tight=False)
    possible = s+ds >= (s-ds).max(1,keepdims=True)-margin
    box = np.full((len(cells),len(experts),4),np.nan)
    safe = np.zeros_like(possible)
    for k,(layer,last) in enumerate(experts):
        use = np.flatnonzero(possible[:,k])
        if not len(use):
            continue
        sub = hidden(select(state,use),layer)
        pos,rad,j,err = output(sub,last,tight=expanded)
        if expanded:
            # One fixed nominal matrix works for every chord in this box.
            safe[use,k] = abs(sv2(j)[0])-sv2(err)[1]>1.e-8
        else:
            box[use,k] = np.c_[pos-rad,pos+rad]
    return safe if expanded else box


def near(name, p, q, x, y, h):
    if name=='sphere':
        # Each cube-face cell lies within angular radius sqrt(2)*h. We
        # enclose the union in a cap about p of radius 3*sqrt(2)*h.
        return np.sum((x-y)**2,1) < (2*np.sin(.99999*np.sqrt(2)*h))**2
    a,b = p.T
    u,v = q.T
    wrap = abs(a-u)>np.pi
    if name in ('klein','mobius'):
        v = np.where(wrap,-v,v)
    da = np.minimum(abs(a-u),2*np.pi-abs(a-u))
    db = abs(b-v)
    if name!='mobius':
        db = abs((b-v+np.pi)%(2*np.pi)-np.pi)
    return np.maximum(da,db) <= 2.00001*h


def run(net,name,n,margin,depth,max_cells=350000):
    model = layers(net,name)
    h = 1./n if name=='sphere' else np.pi/n
    u = (np.arange(n)+.5)*2*h
    offsets = np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
    if name=='sphere':
        cells = np.stack(np.meshgrid(np.arange(6),u-1,u-1),-1).reshape(-1,3)
        offsets = np.c_[np.zeros(4),offsets]
    else:
        v = u-np.pi if name=='mobius' else u
        cells = np.stack(np.meshgrid(u,v),-1).reshape(-1,2)
    levels = []
    parents = None
    pending = {}
    for level in range(depth+1):
        if len(cells)>max_cells:
            break
        t0 = time.monotonic()
        # Slight expansion also covers roundoff at identified parameter edges.
        batches = [cells[i:i+384] for i in range(0,len(cells),384)]
        box = np.concatenate([bounds(name,c,h,model,margin,False) for c in batches])
        big = 3.0001*h
        safe = np.concatenate([bounds(name,c,big,model,margin,True) for c in batches])
        x = frame(name,cells,h)[0]
        unresolved = np.zeros(len(cells),bool)
        count, left = 0,0
        next_pairs = {}
        for k in range(box.shape[1]):
            if parents is not None and k not in pending:
                continue
            queue = []
            ids = np.flatnonzero(np.isfinite(box[:,k,0]))
            if not len(ids):
                continue
            boxes = shapely.box(*box[ids,k].T)
            tree = shapely.STRtree(boxes)
            for start in range(0,len(ids),1024):
                a,b = tree.query(boxes[start:start+1024])
                a += start
                ii = a<=b
                a,b = ids[a[ii]],ids[b[ii]]
                if parents is not None:
                    # Previously separated parent pairs stay separated. Testing
                    # them again introduces artificial neighbors at every scale.
                    keys = parents[a]*previous_count+parents[b]
                    old = pending[k]
                    idx = np.minimum(np.searchsorted(old,keys),len(old)-1)
                    keep = old[idx]==keys
                    a,b = a[keep],b[keep]
                    if not len(a):
                        continue
                close = near(name,cells[a],cells[b],x[a],x[b],h)
                bad = ~(close & (safe[a,k]|safe[b,k]))
                unresolved[a[bad]] = True
                unresolved[b[bad]] = True
                if bad.any():
                    queue.append(a[bad]*len(cells)+b[bad])
                count += len(a)
                left += int(bad.sum())
            if queue:
                next_pairs[k] = np.unique(np.concatenate(queue))
        row = dict(name=name,level=level,cells=len(cells),width=2*h,
                   pairs=count,undecided=left,refine=int(unresolved.sum()))
        print(row,round(time.monotonic()-t0,1),flush=True)
        levels.append(row)
        if not left or level==depth:
            break
        previous_count = len(cells)
        parents = np.repeat(np.flatnonzero(unresolved),4)
        pending = next_pairs
        h /= 2
        cells = (cells[unresolved,None]+offsets[None]*h).reshape(-1,cells.shape[1])
    return levels


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('names',nargs='+',choices=['sphere','torus','mobius','klein'])
    p.add_argument('--n',type=int,default=64)
    p.add_argument('--margin',type=float,default=.5)
    p.add_argument('--depth',type=int,default=5)
    a = p.parse_args()
    torch.set_num_threads(1)
    for name in a.names:
        net = load(name,a.tag).double().eval()
        results = run(net,name,a.n,a.margin,a.depth)
        with (OUT/a.tag/f'pairs_{name}_{a.n}_{a.margin:g}.csv').open('w',newline='') as file:
            writer = csv.DictWriter(file,fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
