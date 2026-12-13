"""Numerical disk/injectivity check on a sphere triangulated via its convex hull."""
import sys
import numpy as np
import torch
from scipy.spatial import ConvexHull
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import LinearRing
import folds as f


def sphere_mesh(n):
    # Uniform-area Fibonacci vertices, sphere convex hull, outward faces.
    i = np.arange(n) + 0.5
    angle = np.pi * (3 - np.sqrt(5)) * i
    uv = np.c_[angle / f.tau % 1, 0.5 + np.arcsin(2 * i / n - 1) / np.pi]
    x = f.native(uv)
    tri = ConvexHull(x).simplices.copy()
    a, b, c = x[tri].transpose(1, 0, 2)
    prod = lambda a, b: np.sum(a * b, axis=1)
    det = prod(a, np.cross(b, c))
    area = 2 * np.arctan2(abs(det), 1 + prod(a, b) + prod(a, c) + prod(b, c))
    tri[det < 0] = tri[det < 0, ::-1]
    assert abs(area.sum() - 4 * np.pi) < 1.0e-7
    return uv, x, tri, area / area.sum()


def encode(uv):
    rows = []
    for b in np.array_split(uv, (len(uv) + 2047) // 2048):
        h = f.latent(b)
        k = f.model.moe.gate(h).argmax(1)
        z = torch.stack([e.encoder(h) for e in f.model.moe.experts], dim=1)[torch.arange(len(b)), k]
        rows.append(np.c_[k.numpy(), z.numpy()])
    y = np.concatenate(rows)
    return y[:, 0].astype(int), y[:, 1:]


def topology(tri, z):
    ids, t = np.unique(tri, return_inverse=True)
    t = t.reshape(-1, 3)
    edges = np.vstack((t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]))
    unique, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    assert (count <= 2).all()
    outer = unique[count == 1]
    graph = csr_matrix((np.ones(len(unique)), unique.T), shape=(len(ids), len(ids)))
    num = connected_components(graph, directed=False, return_labels=False)
    euler = len(ids) - len(unique) + len(t)
    # Every edge on the topological boundary must belong to one simple loop.
    neighbors = {}
    for a, b in outer:
        neighbors.setdefault(a, []).append(b)
        neighbors.setdefault(b, []).append(a)
    deg = np.array([len(adj) for adj in neighbors.values()])
    loop = []
    if len(deg) and (deg == 2).all():
        loop = [outer[0, 0], outer[0, 1]]
        while len(loop) <= len(outer):
            a, b = neighbors[loop[-1]]
            new = a if b == loop[-2] else b
            if new == loop[0]:
                break
            loop.append(new)
    single = len(loop) == len(outer) and len(loop) > 0
    simple = single and LinearRing(z[ids[loop]]).is_simple
    a, b, c = z[tri].transpose(1, 0, 2)
    det = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
    return dict(
        vertices=len(ids),
        edges=len(unique),
        faces=len(t),
        components=num,
        euler=euler,
        boundary_edges=len(outer),
        one_boundary=single,
        planar_boundary_simple=simple,
        pos=(det > 0).sum(),
        neg=(det < 0).sum(),
        flat=(det == 0).sum(),
        min_abs_det=abs(det).min(),
    )


def main(n):
    f.load('sphere')
    uv, x, tri, area = sphere_mesh(n)
    labels, z = encode(uv)
    out = []
    for k in np.unique(labels):
        # Use faces with all three vertices assigned to this expert.
        match = (labels[tri] == k).all(1)
        r = dict(n=n, expert=k, area=area[match].sum(), **topology(tri[match], z))
        print(r)
        out.append(r)
    print('total area on same-expert triangles', sum(r['area'] for r in out))
    f.save(f.OUT / f'sphere_mesh_{n}.csv', out)


if __name__ == '__main__':
    for n in sys.argv[1:]:
        main(int(n))
