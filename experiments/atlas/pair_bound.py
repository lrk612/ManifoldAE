"""Numerically enclose chart injectivity on the three rectangular parameterizations.

Each viable cell carries an interval for the two unit directional derivatives.
Join two points by a coordinatewise monotone path through adjacent cells. After
dividing each integrated row by its positive total weight, the secant uses a
matrix in the entrywise hull of those intervals. A determinant excluding zero
therefore rules out a collision. Far cells can instead be separated in latent
space. This checks the ideal Softplus network in float64 without directed
rounding. A nonempty queue is inconclusive, not evidence of a collision.
"""
import argparse
import csv
import time

import numpy as np
import shapely
import torch
from certify import frame, hidden, layers, norm, output, select
from pilot import load, OUT


def directions(name, cells, h, r):
    """Upper bounds on speed and unit-frame displacement along each coordinate."""
    u, v = cells.T
    one = np.ones_like(u)
    if name == 'torus':
        speed = np.c_[1+.5*np.cos(v)+.5*h, .5*one]
        # The first vector is azimuthal. The second is a spherical direction.
        turn = np.c_[one*h, one*np.sqrt(2)*h]
    elif name == 'mobius':
        v = v/(2*np.pi)
        radius = 1+v*np.cos(u/2)+(.25+1/(2*np.pi))*h
        speed = np.c_[np.hypot(radius, .5*(abs(v)+h/(2*np.pi))), one/(2*np.pi)]
        # certify.surface bounds both unit-vector displacements in Frobenius norm.
        turn = np.c_[r[:, 2], one*np.sqrt(1.25)*h]
    elif name == 'klein':
        length = np.hypot(2+np.cos(v), .5*np.sin(v))
        speed = np.c_[(length+h)/3, one/3]
        # Upper bounds on partials of e are 1 and 1/2, of f are 1 and 1.
        turn = np.c_[one*1.5*h, one*2*h]
    else:
        raise ValueError(name)
    return speed, turn


def tangent(state, last, turn):
    """Bound the network derivative on the two moving unit vectors."""
    x, _, j, _, _, tape = state
    w, b = last
    jac = j @ w
    delta, back = 0., w.T
    for a, slope, local in reversed(tape):
        delta = delta + local @ abs(back).swapaxes(-1, -2)
        back = (back*slope[:, None]) @ a.T
    # Relative to center vector i, the parallel displacement of a unit vector
    # is <= turn_i^2 / 2. Its perpendicular displacement is <= turn_i.
    radius = delta[:, :2].copy()
    bound = abs(jac)+delta
    for i in range(2):
        t = turn[:, i:i+1]
        radius[:, i] += t*norm(np.delete(bound, i, axis=1)) + .5*t*t*bound[:, i]
    return x @ w+b, jac[:, :2], radius


def bounds(name, cells, h, model, margin):
    common, gate, experts = model
    x, q, r = frame(name, cells, h)
    speed, turn = directions(name, cells, h, r)
    state = x, np.zeros_like(x), q, np.zeros_like(q), r, []
    for layer in common:
        state = hidden(state, layer)
    s, ds, _, _ = output(hidden(state, gate[0]), gate[1], tight=False)
    if not np.isfinite(s+ds).all():
        raise FloatingPointError('Nonfinite gate bound')
    viable = s+ds >= (s-ds).max(1, keepdims=True)-margin-1.e-12
    data = np.full((*s.shape, 12), np.nan)
    for k, (layer, last) in enumerate(experts):
        ids = np.flatnonzero(viable[:, k])
        if not len(ids):
            continue
        z, jac, err = tangent(hidden(select(state, ids), layer), last, turn[ids])
        steps = speed[ids]*h
        # Integrate the derivative intervals along a monotone segment from
        # the center. The two signed coefficients are bounded by steps.
        block = np.c_[z, steps, jac.reshape(-1, 4), err.reshape(-1, 4)]
        if not np.isfinite(block).all():
            raise FloatingPointError('Nonfinite expert bound')
        data[ids, k] = block
    return data


def project(block, axis=None):
    """Enclose cell images on a chosen latent axis or on both standard axes."""
    z, steps = block[:, :2], block[:, 2:4]
    jac = block[:, 4:8].reshape(-1, 2, 2)
    err = block[:, 8:12].reshape(-1, 2, 2)
    if axis is None:
        rad = (steps[:, :, None]*(abs(jac)+err)).sum(1)+1.e-12
        return np.c_[z-rad, z+rad]
    slope = abs((jac*axis[:, None]).sum(2))+(err*abs(axis[:, None])).sum(2)
    return (steps*slope).sum(1)


def separate(a, b):
    """Support function test on the four normals of the linearized cell edges."""
    diff = a[:, :2]-b[:, :2]
    ok = np.zeros(len(a), bool)
    for cell in (a, b):
        for j in (4, 6):
            axis = np.c_[cell[:, j+1], -cell[:, j]]
            ok |= abs((diff*axis).sum(1)) > project(a, axis)+project(b, axis)+1.e-12
    return ok


def regular(low, high):
    """True iff the interval determinant excludes zero (up to a safety margin)."""
    def product(i, j):
        p = np.stack([a[:, i]*b[:, j] for a in (low, high) for b in (low, high)])
        return p.min(0), p.max(0)
    lo, hi = product(0, 3)
    a, b = product(1, 2)
    return (lo>b+1.e-12) | (hi<a-1.e-12)


def lift(name, a, b, n):
    """Shortest grid offsets in a common lift, including the twisted u seam."""
    du = (b[:, 0]-a[:, 0]+n//2)%n-n//2
    flip = (name != 'torus') & (du != b[:, 0]-a[:, 0])
    dv = np.where(flip, n-1-b[:, 1], b[:, 1])-a[:, 1]
    if name != 'mobius':
        dv = (dv+n//2)%n-n//2
    return np.c_[du, dv]


def monotone(name, pos, delta, n, lookup, block):
    """Move by one cell in each unfinished direction at each step.

    Successive cells meet in an edge or corner. Choose that boundary value on
    axes still moving, and hold the destination coordinate on finished axes.
    For axes that never move between cells, interpolate within their common
    interval. Missing intermediate derivatives force an inconclusive result.
    """
    low, high = np.inf, -np.inf
    for t in range(abs(delta).max()+1):
        p, q = (pos+np.clip(delta, -t, t)).T
        flip = (name != 'torus') & ((p<0) | (p>=n))
        idx = (p%n)*n + np.where(flip, n-1-q, q)%n
        rows = lookup.get(idx)
        jac = block[rows, 4:8].copy()
        jac[rows<0] = np.nan
        jac[flip, 2:] *= -1
        err = block[rows, 8:12]
        low = np.minimum(low, jac-err)
        high = np.maximum(high, jac+err)
    return regular(low, high)


class Index:
    """Map integer cell coordinates to rows of the adaptively refined grid."""
    def __init__(self, cells, n):
        keys = cells[:, 0]*n+cells[:, 1]
        self.order = keys.argsort()
        self.keys = keys[self.order]

    def get(self, ids):
        i = np.minimum(self.keys.searchsorted(ids), len(self.keys)-1)
        return np.where(self.keys[i] == ids, self.order[i], -1)

def run(net, name, n=64, margin=.5, depth=5, max_cells=350000, reach=3):
    if (n<32 or depth<0 or not np.isfinite(margin) or margin<0
            or max_cells<n**2 or reach<1):
        raise ValueError('Invalid grid size, depth, margin, reach or cell budget.')
    model = layers(net, name)
    cells = np.indices((n, n), dtype=np.int64).reshape(2, -1).T
    offsets = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    levels = []
    pending = None
    for level in range(depth+1):
        t0 = time.monotonic()
        h = np.pi/n
        angles = (cells+.5)*2*h
        if name == 'mobius':
            angles[:, 1] -= np.pi
        data = np.concatenate([bounds(name, angles[i:i+384], h, model, margin)
                               for i in range(0, len(cells), 384)])
        lookup = Index(cells, n)
        unresolved = np.zeros(len(cells), bool)
        count, left = 0, 0
        next_pairs = {}
        for k in range(data.shape[1]):
            if pending is not None and k not in pending:
                continue
            block = data[:, k]
            ids = np.flatnonzero(np.isfinite(block[:, 0]))
            if not len(ids):
                continue
            boxes = shapely.box(*project(block[ids]).T)
            tree = shapely.STRtree(boxes)
            queue = []
            for start in range(0, len(ids), 1024):
                a, b = tree.query(boxes[start:start+1024])
                a += start
                use = a<=b
                a, b = ids[a[use]], ids[b[use]]
                if pending is not None:
                    # Children are ordered by parent, hence parent[a] <= parent[b].
                    keys = parent[a]*previous_count+parent[b]
                    old = pending[k]
                    use = old[np.minimum(old.searchsorted(keys), len(old)-1)] == keys
                    a, b = a[use], b[use]
                count += len(a)
                delta = lift(name, cells[a], cells[b], n)
                dist = abs(delta).max(1)
                ok = np.zeros(len(a), bool)
                near = dist <= reach
                if near.any():
                    ok[near] = monotone(name, cells[a[near]], delta[near], n, lookup, block)
                far = ~ok & (dist>1)
                if far.any():
                    ok[far] = separate(block[a[far]], block[b[far]])
                a, b = a[~ok], b[~ok]
                if len(a):
                    unresolved[a] = unresolved[b] = True
                    queue.append(a*len(cells)+b)
                    left += len(a)
            if queue:
                next_pairs[k] = np.unique(np.concatenate(queue))
        row = dict(name=name, level=level, cells=len(cells), width=2*h,
                   pairs=count, undecided=left, refine=int(unresolved.sum()))
        print(row, round(time.monotonic()-t0, 1), flush=True)
        levels.append(row)
        if not left or level == depth or 4*unresolved.sum() > max_cells:
            break
        previous_count = len(cells)
        parent = np.repeat(np.flatnonzero(unresolved), 4)
        pending = next_pairs
        n *= 2
        cells = (cells[unresolved, None]*2+offsets).reshape(-1, 2)
    return levels


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('names', nargs='+', choices=['torus', 'mobius', 'klein'])
    p.add_argument('--n', type=int, default=64)
    p.add_argument('--margin', type=float, default=.5)
    p.add_argument('--depth', type=int, default=5)
    p.add_argument('--max-cells', type=int, default=350000)
    args = p.parse_args()
    if (args.n < 32 or args.depth < 0 or args.margin < 0
            or not np.isfinite(args.margin) or args.max_cells < args.n**2):
        p.error('Invalid grid size, depth, margin or cell budget.')
    torch.set_num_threads(1)
    for name in args.names:
        net = load(name, args.tag).double().eval()
        results = run(net, name, args.n, args.margin, args.depth, args.max_cells)
        path = OUT/args.tag/f'pair_bound_{name}_{args.n}_{args.margin:g}.csv'
        with path.open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        print(name, 'inconclusive' if results[-1]['undecided'] else 'numerically separated')
