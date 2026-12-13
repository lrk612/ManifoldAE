"""Numerical injectivity of sphere charts on six radially projected cube faces.

On adjacent cells, unfold the faces about their common edge. A monotone path
in the resulting two coordinates gives a secant with one averaged derivative
per moving coordinate. Check all four choices of the two rows' source cells
before taking convex combinations. Distant cells are separated in the latent
plane by support projections. Models use ideal Softplus in float64 without
outward rounding. A nonempty final queue is inconclusive.
"""
import argparse
import csv
import time

import numpy as np
import shapely
import torch

from certify import hidden, layers, norm, output, select
from pair_bound import project, separate
from pilot import OUT, load


# Signed face normal and coordinate vectors, in certify.frame order.
BASES = np.stack([np.roll(np.eye(3, dtype=np.int64), a, 1) * (1 if a<3 else -1)
                  for a in range(6)])


def geometry(cells, n):
    """Integer cube centers with cell side 2. Every cell includes its boundary."""
    basis = BASES[cells[:, 0]]
    raw = basis[:, 0]*n + ((2*cells[:, 1:]+1-n)[:, :, None]*basis[:, 1:]).sum(1)
    return raw, basis


def cap(cells, n):
    raw, basis = geometry(cells, n)
    normal = raw/norm(raw)[:, None]
    axes = basis[:, 1:]
    directions = axes - (axes*normal[:, None]).sum(2, keepdims=True)*normal[:, None]
    directions /= norm(directions, 2)[:, :, None]
    first = directions[:, 0]
    q = np.stack([first, np.cross(normal,first), normal], 1)
    # Each corner lies in this cap of radius < pi/2. Its cone is convex,
    # hence contains the entire radial projection of the square.
    corners = raw[:, None] + np.array([[-1,-1],[-1,1],[1,-1],[1,1]]) @ axes
    unit = corners/norm(corners,2)[:, :, None]
    chord = norm(unit-normal[:, None],2).max(1)+1.e-14
    angle = 2*np.arcsin(.5*chord)
    r = np.c_[np.sin(angle), .5*chord**2, angle, .5*angle**2]
    # Derivative of normalization along a cube axis a has length
    # sqrt(1-(a.x)^2)/|raw|. Bound both factors on the square.
    uv = abs(2*cells[:, 1:]+1-n)
    lo, hi = np.maximum(uv-1, 0).astype(float), (uv+1).astype(float)
    minlen = np.sqrt(n**2+(lo**2).sum(1,keepdims=True))
    maxlen = np.sqrt(n**2+(hi**2).sum(1,keepdims=True))
    steps = np.sqrt(1-(lo/maxlen)**2)/minlen
    return normal,q,r,directions,steps


def directional(state, last, directions, q):
    """Enclose network derivatives along both normalized cube directions."""
    x, _, j, _, r, tape = state
    w,b = last
    jac = j @ w
    delta, back = 0., w.T
    for a,slope,local in reversed(tape):
        delta = delta + local @ abs(back).swapaxes(-1,-2)
        back = (back*slope[:,None]) @ a.T
    rows = directions @ q[:, :2].swapaxes(1,2)
    center = rows @ jac[:, :2]
    err = abs(rows) @ delta[:, :2]
    # For u(x)=normalized(a-(a.x)x), ||Du|| on the tangent plane is
    # max(1, |a.x|/sqrt(1-(a.x)^2)) = 1 on this face. The geodesic to
    # the center stays in the face, so ||u(x)-u(center)|| <= angle.
    # Its parallel component is at most half the squared displacement.
    orth = rows[:, :, ::-1]*[1,-1]
    other = abs(orth @ jac[:, :2])+abs(orth) @ delta[:, :2]
    normal = abs(jac[:, 2:])+delta[:, 2:]
    angle = r[:, 2:3, None]
    radius = err + angle*np.hypot(other,normal) + .5*angle**2*(abs(center)+err)
    return x @ w+b, center, radius


def bounds(cells, n, model, margin):
    common, gate, experts = model
    x,q,r,directions,steps = cap(cells, n)
    state = x, np.zeros_like(x), q, np.zeros_like(q), r, []
    for layer in common:
        state = hidden(state, layer)
    s,ds,_,_ = output(hidden(state, gate[0]), gate[1], tight=False)
    if not np.isfinite(s+ds).all():
        raise FloatingPointError('Nonfinite gate bound')
    viable = s+ds >= (s-ds).max(1,keepdims=True)-margin-1.e-12
    blocks = np.full((*s.shape, 12), np.nan)
    for k,(layer,last) in enumerate(experts):
        ids = np.flatnonzero(viable[:,k])
        if not len(ids):
            continue
        active = hidden(select(state,ids),layer)
        z,jac,err = directional(active,last,directions[ids],q[ids])
        block = np.c_[z,steps[ids],jac.reshape(-1,4),err.reshape(-1,4)]
        if not np.isfinite(block).all():
            raise FloatingPointError('Nonfinite expert bound')
        blocks[ids,k] = block
    return blocks


def unfold(a,b):
    """Signed row permutations for faces meeting across an edge."""
    # From face A to B, travel along +normal_B then -normal_A.
    # The other coordinate is along the common edge on both faces.
    edge = np.cross(a[:,0],b[:,0])
    p = np.stack([b[:,0],edge],1) @ a[:,1:].swapaxes(1,2)
    q = np.stack([-a[:,0],edge],1) @ b[:,1:].swapaxes(1,2)
    return p,q


def determinant(u,v,du,dv):
    """Lower and upper bounds on the determinant with separately bounded rows."""
    def product(x,y,r,s):
        p = np.stack([(x+i*r)*(y+j*s) for i in (-1,1) for j in (-1,1)])
        return p.min(0),p.max(0)
    a,b = product(u[:,0],v[:,1],du[:,0],dv[:,1])
    c,d = product(u[:,1],v[:,0],du[:,1],dv[:,0])
    return a-d,b-c


def adjacent(a,b,block,basis):
    """Two closed squares in a plane sharing an edge or a corner, or identical."""
    j = block[a,4:8].reshape(-1,2,2)
    k = block[b,4:8].reshape(-1,2,2)
    dj = block[a,8:12].reshape(-1,2,2)
    dk = block[b,8:12].reshape(-1,2,2)
    cross = (basis[a,0]!=basis[b,0]).any(1)
    if cross.any():
        p,q = unfold(basis[a[cross]],basis[b[cross]])
        j[cross], k[cross] = p @ j[cross], q @ k[cross]
        dj[cross], dk[cross] = abs(p) @ dj[cross], abs(q) @ dk[cross]
    # A coordinatewise monotone path exists via the shared edge or corner.
    # Its component speeds have fixed sign. The two integrated unit rows
    # lie in independent convex hulls. The determinant is bilinear.
    pos = np.ones(len(a),bool)
    neg = np.ones(len(a),bool)
    for mu,du in ((j,dj),(k,dk)):
        for mv,dv in ((j,dj),(k,dk)):
            lo,hi = determinant(mu[:,0],mv[:,1],du[:,0],dv[:,1])
            pos &= lo>1.e-12
            neg &= hi< -1.e-12
    return pos | neg


def run(net, n=32, margin=.5, depth=5, max_cells=350000):
    if n<16 or depth<0 or margin<0 or not np.isfinite(margin) or max_cells<6*n**2:
        raise ValueError('Invalid grid size, depth, margin or cell budget.')
    model = layers(net,'sphere')
    cells = np.indices((6,n,n),dtype=np.int64).reshape(3,-1).T
    offsets = np.array([[0,i,j] for i in (0,1) for j in (0,1)])
    levels, pending = [],None
    for level in range(depth+1):
        t0 = time.monotonic()
        raw,basis = geometry(cells,n)
        data = np.concatenate([bounds(cells[i:i+384],n,model,margin)
                               for i in range(0,len(cells),384)])
        unresolved = np.zeros(len(cells),bool)
        count, left, next_pairs = 0,0,{}
        for k in range(data.shape[1]):
            if pending is not None and k not in pending:
                continue
            block = data[:,k]
            ids = np.flatnonzero(np.isfinite(block[:,0]))
            if not len(ids):
                continue
            boxes = shapely.box(*project(block[ids]).T)
            tree = shapely.STRtree(boxes)
            queue = []
            for start in range(0,len(ids),512):
                a,b = tree.query(boxes[start:start+512])
                a += start
                use = a<=b
                a,b = ids[a[use]],ids[b[use]]
                if pending is not None:
                    keys = parent[a]*previous_count+parent[b]
                    old = pending[k]
                    use = old[np.minimum(old.searchsorted(keys),len(old)-1)]==keys
                    a,b = a[use],b[use]
                count += len(a)
                # Different faces have odd center displacement along both
                # normals. A maximum displacement <=2 implies they touch.
                near = abs(raw[a]-raw[b]).max(1)<=2
                ok = np.zeros(len(a),bool)
                if near.any():
                    ok[near] = adjacent(a[near],b[near],block,basis)
                if (~near).any():
                    ok[~near] = separate(block[a[~near]],block[b[~near]])
                a,b = a[~ok],b[~ok]
                if len(a):
                    unresolved[a] = unresolved[b] = True
                    queue.append(a*len(cells)+b)
                    left += len(a)
            if queue:
                next_pairs[k] = np.unique(np.concatenate(queue))
        row = dict(name='sphere',level=level,cells=len(cells),width=2./n,
                   pairs=count,undecided=left,refine=int(unresolved.sum()))
        print(row,round(time.monotonic()-t0,1),flush=True)
        levels.append(row)
        if not left or level==depth or 4*unresolved.sum()>max_cells:
            break
        previous_count = len(cells)
        parent = np.repeat(np.flatnonzero(unresolved),4)
        pending = next_pairs
        cells = (cells[unresolved,None]*[1,2,2]+offsets).reshape(-1,3)
        n *= 2
    return levels


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tags',nargs='+')
    p.add_argument('--n',type=int,default=32)
    p.add_argument('--margin',type=float,default=.5)
    p.add_argument('--depth',type=int,default=5)
    p.add_argument('--max-cells',type=int,default=350000)
    cfg = p.parse_args()
    if (cfg.n<16 or cfg.depth<0 or cfg.margin<0 or not np.isfinite(cfg.margin)
            or cfg.max_cells<6*cfg.n**2):
        p.error('Invalid grid size, depth, margin or cell budget.')
    torch.set_num_threads(1)
    for tag in cfg.tags:
        net = load('sphere',tag).double().eval()
        rows = run(net,cfg.n,cfg.margin,cfg.depth,cfg.max_cells)
        path = OUT/tag/f'sphere_bound_sphere_{cfg.n}_{cfg.margin:g}.csv'
        with path.open('w',newline='') as file:
            writer = csv.DictWriter(file,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(tag,'inconclusive' if rows[-1]['undecided'] else 'numerically separated')
