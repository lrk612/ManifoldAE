"""Finite, ordered checks on a simple path or one traversal of a circle."""
import numpy as np


def _runs(mask,closed):
    ids = np.flatnonzero(mask)
    if not len(ids):
        return []
    # Cut at an excluded site, or include the closing edge of the entire circle.
    if closed and len(ids)==len(mask):
        return [np.r_[ids,0]]
    runs = np.split(ids,np.flatnonzero(np.diff(ids)>1)+1)
    if closed and mask[0] and mask[-1]:
        runs = [np.r_[runs[-1],runs[0]],*runs[1:-1]]
    return runs


def _measure(mask,z,distance,closed):
    components = reversals = flat = overlaps = 0
    minimum = np.inf
    for keep,code in zip(mask.T,z.T):
        runs = _runs(keep,closed)
        components = max(components,len(runs))
        intervals = []
        for ids in runs:
            y = code[ids]
            intervals.append((y.min(),y.max()))
            if len(y)<2:
                continue
            slope = np.diff(y)/distance[ids[:-1]]
            minimum = min(minimum,np.abs(slope).min())
            flat += int((np.abs(slope)<=1.e-10).sum())
            signs = np.sign(slope[slope!=0])
            if closed and keep.all() and len(signs):
                signs = np.r_[signs,signs[0]]
            reversals += int((signs[1:]!=signs[:-1]).sum())
        if len(intervals)>1:
            # For each start, subtract earlier intervals ending strictly before it.
            lo,hi = np.sort(intervals,axis=0).T
            overlaps += int((np.arange(len(lo))-np.searchsorted(hi,lo)).sum())
    return dict(active=int(mask.any(0).sum()),components=components,
                reversals=reversals,min_slope=None if minimum==np.inf else float(minimum),
                flat=flat,overlaps=overlaps)


def ordered(scores,z,distance,closed=False):
    """Audit [n,K] logits and scalar codes in observation order, without sorting z.

    Distance i goes from i to i+1, wrapping only on a closed input. Components
    is the largest run count of one expert. Reversals skip zero increments.
    Overlaps count touching or intersecting ranges of distinct runs of the same
    expert. Min slope is absolute and absent when there is no in-domain edge.
    """
    scores,z,distance = (v.detach().double().cpu().numpy() for v in (scores,z,distance))
    if scores.ndim!=2 or min(scores.shape)<1 or z.shape!=scores.shape:
        raise ValueError('Expected two nonempty [n,K] arrays.')
    if distance.shape!=(len(scores)-1+int(closed),) or (distance<=0).any():
        raise ValueError('Need one positive length per edge in traversal order.')
    if not all(np.isfinite(v).all() for v in (scores,z,distance)):
        raise ValueError('Nonfinite input.')
    gap = scores.max(1,keepdims=True)-scores
    return {domain+'_'+key:value for domain,mask in [('A',gap==0),('U',gap<.5)]
            for key,value in _measure(mask,z,distance,closed).items()}
