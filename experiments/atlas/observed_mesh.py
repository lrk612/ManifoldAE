"""Empirical 2D chart checks on an unordered point cloud, without native coordinates.

Only x defines the mesh. Report PL diagnostics even on incomplete patches so
that local folds remain visible. Neither consensus nor a PL disk certifies
the true support, the network between samples, or continuity at switches.
"""
import numpy as np
from scipy.spatial import cKDTree, Delaunay, QhullError
import torch

from disk import _clip, check
from verify import encode


def _mesh(x, neighbors):
    """Trust a face only when all three local tangent triangulations propose it."""
    low = np.zeros(len(x), dtype=bool)
    thick = np.zeros_like(low)
    votes = []
    for start in range(0, len(x), 256):
        batch = slice(start, start+256)
        idx = neighbors[batch]
        local = x[idx]
        u, s, _ = np.linalg.svd(local-local.mean(1, keepdims=True), full_matrices=False)
        # Heuristics for single strands and for unresolved layers/curvature.
        low[batch] = (s[:, 0] == 0) | (s[:, 1] < .1*s[:, 0])
        if s.shape[1] > 2:
            thick[batch] = s[:, 2] > .5*s[:, 1]
        xy = u[:, :, :2]*s[:, None, :2]
        for i in np.flatnonzero(~(low[batch] | thick[batch])):
            try:
                faces = Delaunay(xy[i]).simplices
            except QhullError:
                continue
            # Index 0 is the anchor. Only this vertex can cast the vote.
            faces = faces[(faces == 0).any(1)]
            a, b, c = xy[i, faces].transpose(1, 0, 2)
            ab, ac = b-a, c-a
            area = abs(ab[:, 0]*ac[:, 1]-ac[:, 0]*ab[:, 1])
            sum_edge2 = (ab**2+ac**2+(b-c)**2).sum(1)
            good = 2*np.sqrt(3)*area > .05*sum_edge2
            votes.append(idx[i, faces[good]])
    faces = np.vstack(votes) if votes else np.empty((0, 3), dtype=np.int64)
    faces, count = np.unique(np.sort(faces, axis=1), axis=0, return_counts=True)
    return faces[count == 3], low, thick


def _open_edges(faces):
    """Unknown source boundary includes nonmanifold edges."""
    edges = faces[:, [[0, 1], [0, 2], [1, 2]]].reshape(-1, 2)
    edges, count = np.unique(edges, axis=0, return_counts=True)
    return edges[count != 2]


def _touches(edges, values, support):
    # Both endpoints may lose the gate while the middle of an edge wins.
    inside = support[edges].any(1)
    rest = edges[~inside]
    possible = (values[rest] >= 0).any(1).all(1)
    return int(inside.sum()) + sum(bool(len(_clip(values[e]))) for e in rest[possible])


def _rows(x, neighbors, logits, codes):
    faces, low, thick = _mesh(x, neighbors)
    edges = _open_edges(faces)
    seen = np.zeros(len(x), dtype=bool)
    seen[faces] = True
    interior = seen.copy()
    interior[edges] = False
    for domain, margin in [('A', 0.), ('U', .5)]:
        for k in range(logits.shape[1]):
            values = logits[:, [k]]-logits+margin
            support = values.min(1) >= 0  # closed PL domain, ties included
            n = int(support.sum())
            covered = int(seen[support].sum())
            boundary = _touches(edges, values, support)
            row = check(faces, logits, codes[:, k], k, margin)
            if row is None:
                row = dict(expert=k, margin=margin, pieces=0, cuts=0, components=0,
                           euler=0, boundaries=0, split_links=0, uncertain=0,
                           degenerate=0, folds=0, contacts=0, disk=0, pl_pass=0)
            if not n:
                status = 'unresolved_empty'
            elif covered < n:
                status = 'unresolved_coverage'
            elif boundary:
                status = 'unresolved_boundary'
            elif row['uncertain']:
                status = 'unresolved_clip'
            else:
                status = 'pl_disk' if row['pl_pass'] else 'pl_issue'
            yield dict(degree=neighbors.shape[1]-1, domain=domain, support=n,
                       covered=covered, coverage=covered/n if n else 0.,
                       interior=int(interior[support].sum()), boundary_edges=boundary,
                       low_rank=int(low[support].sum()), thick=int(thick[support].sum()),
                       status=status, **row)


@torch.no_grad()
def inspect(net, x, degrees=(8, 16, 32)):
    """One row per scale, expert and closed A/U domain. Pass an eval-mode net.

    coverage is the fraction of distinct support sites incident on consensus
    faces. interior counts those away from open edges. Neither measures area.
    A status starting with unresolved takes priority over disk and pl_pass,
    which only describe the interpolated mesh. Low-rank and thick flags can
    overlap. Supply more unique locations than the largest requested degree.
    """
    x = torch.as_tensor(x)
    if x.ndim != 2 or x.shape[1] < 2 or not torch.isfinite(x).all():
        raise ValueError('Expected a finite [n,D] cloud with D >= 2')
    degrees = tuple(degrees)
    if not degrees or min(degrees) < 2 or max(degrees) >= len(x):
        raise ValueError('Expected 2 <= degree < sample count')
    h = torch.cat([encode(net, points) for points in x.split(2048)])
    logits = net.moe.gate(h).double().cpu().numpy()
    codes = torch.stack([e.encoder(h) for e in net.moe.experts], 1).double().cpu().numpy()
    if codes.shape != (*logits.shape, 2):
        raise ValueError('Expected a 2D code for every expert')
    points = x.double().cpu().numpy()
    # Duplicates carry no geometric information. Keep one site per location.
    points, ids = np.unique(points, axis=0, return_index=True)
    logits, codes = logits[ids], codes[ids]
    if len(points) <= max(degrees):
        raise ValueError('Need more distinct locations than the largest degree')
    neighbors = cKDTree(points).query(points, k=max(degrees)+1)[1]
    return [row for d in degrees for row in _rows(points, neighbors[:, :d+1], logits, codes)]
