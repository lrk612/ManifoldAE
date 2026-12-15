"""Dense, held-out chart diagnostics. Native coordinates are used for evaluation only.

The selected vertices induce a full simplicial subcomplex. Its Euler characteristic
and first Betti number (mod 2) describe the PL superlevel set of the interpolated
binary labels at 1/2. Intersections use only fully selected simplices. A clean
mesh cannot certify the neural map between samples. Refine n to test stability.
"""
import argparse
import csv
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import shapely
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from core.model import MoE_BottleneckNet
from manifolds.datasets import ManifoldDataset, klein_embedding

SYSTEMS = ('circle', 'sphere', 'torus', 'mobius', 'klein')


def _surface(name, u, v):
    if name == 'torus':
        r = 1 + .5*np.cos(v)
        return np.c_[r*np.cos(u), r*np.sin(u), .5*np.sin(v)]
    if name == 'mobius':
        r = 1 + v*np.cos(u/2)
        return np.c_[r*np.cos(u), v*np.sin(u/2), r*np.sin(u)]
    return klein_embedding(u, v)


@lru_cache(maxsize=3)
def _mesh(name, n):
    """Fibonacci sphere, closed circle, or n-by-n triangulated parameter grid."""
    if name not in SYSTEMS or n < 4:
        raise ValueError('Expected a known manifold and n >= 4')
    # Packed edge indices exceed signed int32 at the 256 x 256 audit grid.
    i = np.arange(n if name == 'circle' else n*n, dtype=np.int64)
    if name == 'circle':
        t = (i+.5)*2*np.pi/n
        x = np.c_[np.cos(t), np.sin(t)]
        basis = np.c_[-np.sin(t), np.cos(t)][:, :, None]
        edges = np.c_[i, (i+1) % n]
        return x, basis, edges, np.ones(n), None, None, None
    if name == 'sphere':
        longitude = np.pi*(3-np.sqrt(5))*(i+.5)
        z = 2*(i+.5)/len(i)-1
        r = np.sqrt(1-z*z)
        x = np.c_[r*np.cos(longitude), r*np.sin(longitude), z]
        du = np.c_[-np.sin(longitude), np.cos(longitude), np.zeros(len(i))]
        dv = np.cross(x, du)
        faces = ConvexHull(x).simplices.astype(np.int64)  # packed edge IDs need n^4 range
    else:
        u = (i//n+.5)*2*np.pi/n
        # Include the physical edge of the strip. Closed v coordinates use midpoints.
        v = (i % n)/(n-1)-.5 if name == 'mobius' else (i % n+.5)*2*np.pi/n
        x = _surface(name, u, v)
        eps = 1.e-5
        du = _surface(name, u+eps, v)-_surface(name, u-eps, v)
        dv = _surface(name, u, v+eps)-_surface(name, u, v-eps)
        grid = i.reshape(n, n)
        along = np.roll(grid, -1, axis=0)
        if name in ('klein', 'mobius'):
            along[-1] = grid[0, ::-1]   # (u+2pi, v) ~ (u, -v)
        cols = np.arange(n-1 if name == 'mobius' else n)
        a, b, c, d = [m[:, j].ravel() for m in (grid, along)
                      for j in (cols, (cols+1) % n)]
        faces = np.vstack((np.c_[a, c, d], np.c_[a, d, b]))
    du /= np.linalg.norm(du, axis=1, keepdims=True)
    dv -= (dv*du).sum(1, keepdims=True)*du
    dv /= np.linalg.norm(dv, axis=1, keepdims=True)
    basis = np.stack((du, dv), axis=-1)
    ij = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]], axis=2).reshape(-1, 2)
    ids, inverse, counts = np.unique(ij[:, 0]*len(i)+ij[:, 1], return_inverse=True,
                                     return_counts=True)
    edges = np.stack(divmod(ids, len(i)), axis=-1)
    parity = np.ones(len(edges))
    if name in ('mobius', 'klein'):
        parity[np.diff(edges//n, axis=1).ravel() == n-1] = -1
    assert edges.min() >= 0 and edges.max() < len(i)
    assert counts.max() == 2 and (counts == 1).sum() == (2*n if name == 'mobius' else 0)
    return x, basis, edges, parity, faces, inverse.reshape(-1, 3), counts == 1


def _components(edges, vertices):
    """Count isolated vertices as components."""
    if not len(vertices):
        return 0
    ij = np.searchsorted(vertices, edges)
    g = csr_matrix((np.ones(len(edges), 'b'), ij.T), shape=(len(vertices),)*2)
    return connected_components(g, directed=False, return_labels=False)


def _boundary_count(mask, edges, face_edges, outer):
    # Each cut triangle joins two edge midpoints. Include the selected part
    # of the physical boundary on the Mobius strip, also when the whole strip wins.
    selected = mask[edges]
    cuts = np.flatnonzero(selected[:, 0] != selected[:, 1])
    cross = np.zeros(len(edges), bool)
    cross[cuts] = True
    paths = face_edges[cross[face_edges]].reshape(-1, 2)
    if outer.any():
        use = np.flatnonzero(outer & selected.any(1))
        segments = np.where(selected[use], edges[use]+len(edges), use[:, None])
        paths = np.vstack((paths, segments))
    vertices, degree = np.unique(paths, return_counts=True)
    assert (degree == 2).all()
    return _components(paths, vertices)


def _interval_pairs(edges, z):
    """Count positive-length overlaps between disjoint mesh edges of a circle."""
    if not len(edges):
        return 0
    lo, hi = np.sort(z[edges, 0], axis=1).T
    use = hi > lo
    lo, hi, edges = lo[use], hi[use], edges[use]
    # Count all overlaps, then subtract overlaps between consecutive edges.
    counts = np.searchsorted(np.sort(lo), hi, side='left')
    pairs = counts.sum()-len(lo)*(len(lo)+1)//2
    adj = edges[:, 1] == np.roll(edges[:, 0], -1)
    contact = np.maximum(lo, np.roll(lo, -1)) < np.minimum(hi, np.roll(hi, -1))
    return int(pairs - np.count_nonzero(adj & contact))


def _cross(u, v):
    return u[..., 0]*v[..., 1] - u[..., 1]*v[..., 0]


def _interior(a, b):
    # Strict triangle separating-axis test. For every oriented side of a,
    # some vertex of b must lie on the inside. Also test the reverse order.
    side = np.roll(a, -1, axis=1) - a
    sign = np.sign(_cross(side[:, 0], -side[:, 2]))
    signed = _cross(side[:, :, None], b[:, None] - a[:, :, None])
    return (sign[:, None, None]*signed > 0).any(2).all(1)


def _triangle_pairs(faces, z):
    """Positive-area overlaps of nonincident simplices in the same expert."""
    if not len(faces):
        return 0
    xy = z[faces]
    # Collapsed triangles have no positive-area interior.
    use = _cross(xy[:, 1]-xy[:, 0], xy[:, 2]-xy[:, 0]) != 0
    xy, faces = xy[use], faces[use]
    boxes = shapely.box(*xy.min(1).T, *xy.max(1).T)
    tree = shapely.STRtree(boxes)
    pairs = 0
    for start in range(0, len(faces), 4096):
        a, b = tree.query(boxes[start:start+4096])
        a += start
        unique = a < b
        a, b = a[unique], b[unique]
        far = ~(faces[a, :, None] == faces[b, None, :]).any((1, 2))
        if not far.any():
            continue
        s, t = xy[a[far]], xy[b[far]]
        pairs += int(np.count_nonzero(_interior(s, t) & _interior(t, s)))
    return pairs


@torch.inference_mode(False)
@torch.enable_grad()
def _encode(model, x, basis, projection, margin):
    """Exact neural derivatives restricted to native orthonormal tangent frames."""
    parts = []
    pr = torch.from_numpy(projection.astype(float))
    for start in range(0, len(x), 2048):
        q = torch.from_numpy(x[start:start+2048]).requires_grad_(True)
        h = model.autoencoder.encode(.99*(q @ pr.T), q.new_full((len(q), 1), .99))
        logits = model.moe.gate(h).detach()
        best = logits.argmax(1)
        mask = (logits >= logits.max(1, keepdim=True).values - margin).numpy()
        coords = torch.stack([e.encoder(h) for e in model.moe.experts], dim=1)
        r = torch.arange(len(q))
        axes = basis[start:start+len(q)]
        if coords.size(2) != axes.shape[2]:
            raise ValueError('The expert width must equal the intrinsic dimension')
        # Evaluate each selected expert once per vertex, including the overlap band.
        z = coords.detach().numpy()
        jac = np.full((*z.shape, z.shape[-1]), np.nan)
        for rank in range(mask.sum(1).max()):
            selected = np.flatnonzero(mask.sum(1) > rank)
            idx = logits.argsort(dim=1, descending=True, stable=True)[r, rank]
            values = coords[r, idx]
            grad = [torch.autograd.grad(v.sum(), q, retain_graph=True)[0].numpy()
                    for v in values.unbind(1)]
            jac[selected, idx.numpy()[selected]] = (np.stack(grad, 1) @ axes)[selected]
        parts.append((best.numpy(), mask, z, jac))
    return tuple(np.concatenate(values) for values in zip(*parts))


def _region(k, mask, z, jac, mesh):
    _, _, edges, parity, faces, face_edges, outer = mesh
    ids = np.flatnonzero(mask)
    selected = mask[edges].all(1)
    inside = edges[selected]
    components = _components(inside, ids)
    # Correct orientation reversal when crossing the non-orientable gluing edge.
    det = np.zeros(len(mask))
    det[ids] = np.linalg.det(jac[ids])
    flips = int(np.count_nonzero(det[inside[:, 0]]*det[inside[:, 1]]*parity[selected] < 0))
    sv = np.linalg.svd(jac[ids], compute_uv=False)
    if faces is None:
        euler = len(ids)-len(inside)
        boundaries = int(np.sum(mask[edges[:, 0]] != mask[edges[:, 1]]))
        pairs = _interval_pairs(inside, z)
        b2, count = 0, len(inside)
        disk = components == 1 and boundaries == 2
    else:
        tri = faces[mask[faces].all(1)]
        euler = len(ids)-len(inside)+len(tri)
        boundaries = _boundary_count(mask, edges, face_edges, outer)
        pairs = _triangle_pairs(tri, z)
        # Over Z2 even a closed nonorientable surface carries a top cycle.
        b2 = int(mask.all() and not outer.any())
        count = len(tri)
        disk = components == 1 and boundaries == 1 and euler == 1
    return dict(expert=k, vertices=len(ids), simplices=count, components=components,
                euler=euler, holes=components + b2 - euler, boundaries=boundaries,
                nondisk=int(not disk), edges=len(inside), flips=flips,
                sigma_min=float(sv[:, -1].min()), sigma_max=float(sv[:, 0].max()),
                overlap_pairs=pairs)


def _aggregate(rows):
    keys = ('components', 'nondisk', 'holes', 'boundaries', 'edges', 'flips', 'overlap_pairs')
    result = {k: sum(row[k] for row in rows) for k in keys}
    result.update(active=len(rows), sigma_min=min(r['sigma_min'] for r in rows),
                  sigma_max=max(r['sigma_max'] for r in rows), by_expert=rows)
    return result


def evaluate(model, name, n=128, margin=0.0, seed=1):
    """Use a CPU double eval model. Optional U contains experts within margin logits.

    The mesh has n samples for the circle and n² for surfaces. 'holes' is b1
    over Z2, 'boundaries' counts endpoints or boundary loops, 'flips' counts
    sign-changing native edges after orientation transport. 'overlap_pairs'
    counts disjoint-source simplex pairs with positive-measure PL image overlap.
    U measures the proposed support, not a certified domain of invertibility.
    """
    if margin < 0:
        raise ValueError('margin must be nonnegative')
    mesh = _mesh(name, n)
    pr = ManifoldDataset(name, high_dim=64, seed=seed).projection_matrix
    lab, mask, z, jac = _encode(model, *mesh[:2], pr, margin)
    result = _aggregate([_region(int(k), lab == k, z[:, k], jac[:, k], mesh)
                         for k in np.unique(lab)])
    if margin:
        result['U'] = _aggregate([_region(int(k), mask[:, k], z[:, k], jac[:, k], mesh)
                                  for k in np.flatnonzero(mask.any(0))])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='*', default=list(SYSTEMS))
    parser.add_argument('--log', type=Path, default=ROOT/'log')
    parser.add_argument('--n', type=int, default=128)
    parser.add_argument('--margin', type=float, default=0.)
    parser.add_argument('--output', type=Path, default=HERE/'out/topology')
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.names:
        d = 1 if name == 'circle' else 2
        model = MoE_BottleneckNet(64, intrinsic_dim=d, n_experts=2*d)
        path = args.log/name/'x64_z64/seed1/MoE/model.pth'
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        n = args.n**2 if name == 'circle' else args.n
        result = evaluate(model.double().eval(), name, n, args.margin)
        for label, report in [('A', result), ('U', result.get('U'))]:
            if report is None:
                continue
            print(name, label, {k: v for k, v in report.items() if k not in ('by_expert', 'U')})
            rows.extend(dict(name=name, domain=label, n=n, margin=args.margin, **r)
                        for r in report['by_expert'])
    with (args.output/f'mesh_{args.n}_{args.margin:g}.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
