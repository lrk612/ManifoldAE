"""Held-out neural atlas diagnostics for paired Phase 1 initializations."""
import numpy as np
import torch

import disk
import score
import topology
import transition


def _opportunities(cells):
    """Unordered source simplex pairs with no shared vertex, before encoding."""
    def pairs(count):
        return count*(count-1)//2
    total = pairs(len(cells))-pairs(np.bincount(cells.ravel())).sum()
    if cells.shape[1] == 3:
        # An adjacent pair sharing an edge was subtracted at both endpoints.
        edges = np.sort(cells[:, [[0,1],[1,2],[2,0]]].reshape(-1,2), axis=1)
        total += pairs(np.unique(edges, axis=0, return_counts=True)[1]).sum()
    return int(total)


@torch.no_grad()
def _coverage(net, name, seed, size, margin):
    """Count candidate memberships and successful independent inverses per site."""
    mesh = topology._mesh(name, size)
    cells = mesh[2] if name == 'circle' else mesh[4]
    pr = topology.ManifoldDataset(name, high_dim=64, seed=seed).projection_matrix
    x = torch.from_numpy(mesh[0] @ pr.T)
    radius = (x-x.mean(0)).square().sum(1).mean().sqrt()
    labels, masks, good = [], [], []
    for u in x.split(1024):
        h = transition._features(net, u)
        score_k = net.moe.gate(h)
        candidate = score_k >= score_k.amax(1, keepdim=True)-margin
        f, _ = net.moe.expert_outputs(h)
        y = net.autoencoder.decode(f.flatten(0,1)).unflatten(0, score_k.shape)
        ok = (y-u[:,None]).norm(dim=-1) <= .05*radius
        labels.append(score_k.argmax(1))
        masks.append(candidate)
        good.append((candidate & ok).sum(1))
    a, u, count = torch.cat(labels), torch.cat(masks), torch.cat(good)
    result = dict(mesh_points=len(x), U_overlap_points=int((u.sum(1)>=2).sum()),
                  U_covered_points=int((count>=1).sum()), U_double_ok_points=int((count>=2).sum()))
    for domain, mask in [('A', torch.arange(u.size(1)) == a[:,None]), ('U', u)]:
        result[domain+'_pair_opportunities'] = sum(
            _opportunities(cells[m[cells].all(1)]) for m in mask.numpy().T)
    return result


@torch.inference_mode(False)
@torch.no_grad()
def geometry(net, name, seed, n=96):
    """Return one flat row. Seed identifies the observation projection.

    A is Top1, U the candidate band within 0.5 logits. PL checks clip the
    mesh at ties, so their active counts can differ from vertex counts.
    No crossing means undefined seam scores, never perfect continuity.
    """
    param = next(net.parameters())
    if param.device.type != 'cpu' or param.dtype != torch.float64 or n < 8:
        raise ValueError('Expected CPU float64 model and n >= 8')
    margin = .5
    size = n*n if name == 'circle' else n
    modes = [(m, m.training) for m in net.modules()]
    try:
        net.eval()
        row = dict(grid=n, margin=margin, scan_points=256**2, allocated=len(net.moe.experts))
        scan = score.scan(net, name, n=256, margin=margin, seed=seed)
        row.update({k:v for k,v in scan.items() if not k.startswith('blend')})
        row.update(_coverage(net, name, seed, size, margin))
        mesh = topology.evaluate(net, name, n=size, margin=margin, seed=seed)
        clipped = disk.evaluate(net, name, n=n, margin=margin, seed=seed)
        for domain, result in [('A', mesh), ('U', mesh['U'])]:
            stats = {k:v for k,v in result.items() if k not in ('by_expert','U')}
            stats['inactive'] = row['allocated']-stats['active']
            for key in ('vertices','simplices'):
                stats[key] = sum(r[key] for r in result['by_expert'])
            cells = [r for r in clipped if r['domain'] == domain]
            stats['pl_active'] = len(cells)
            stats['pl_pass'] = sum(r['pl_pass'] for r in cells)
            for key in ('pieces','folds','contacts','degenerate','uncertain'):
                stats['pl_'+key] = sum(r[key] for r in cells)
            row.update({domain+'_'+k:v for k,v in stats.items()})
        seam = transition.evaluate(net, name, n=n, seed=seed)
        for key, value in seam.items():
            if key not in ('system','grid') and not key.startswith(('feature_', 'cycle_z_')):
                row['seam_'+key] = value
        return row
    finally:
        for module, training in modes:
            module.training = training
