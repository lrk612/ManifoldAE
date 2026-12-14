"""Compare residual secants on identical chart points without an N by N matrix."""
import torch


@torch.no_grad()
def scan(x,residuals,limit=128,block=384):
    """Count every valid unordered pair. Keep the worst newly failed pairs by ratio.

    For equal ratios prefer the earlier (i,j) in lexicographic order.
    """
    if x.ndim!=2 or not x.size(1) or x.dtype!=torch.double or 'base' not in residuals:
        raise ValueError('Expected double observations and a base residual.')
    if not isinstance(block,int) or block<1 or not isinstance(limit,int) or limit<0:
        raise ValueError('Invalid block size or pair limit.')
    for r in (x,*residuals.values()):
        if r.shape!=x.shape or r.device!=x.device or r.dtype!=x.dtype or not torch.isfinite(r).all():
            raise ValueError('Expected matching finite tensors.')
    tags = list(residuals)
    counts = torch.zeros((len(tags),2),device=x.device,dtype=torch.long)
    total = counts.new_zeros(2)
    best = {tag:(x.new_empty(0),counts.new_empty((0,2))) for tag in tags}
    for start in range(0,len(x)-1,block):
        def dist(v):
            return torch.cdist(v[start:start+block],v[start:],
                               compute_mode='donot_use_mm_for_euclid_dist')
        dx = dist(x)
        valid = torch.triu(dx>1.e-12,diagonal=1)
        bad = valid & (dist(residuals['base'])>=dx)
        total[0] += valid.count_nonzero()
        total[1] += bad.count_nonzero()
        for index,tag in enumerate(tags):
            if tag=='base':
                continue
            dr = dist(residuals[tag])
            failed = dr>=dx
            lost = valid & failed & ~bad
            counts[index,0] += lost.count_nonzero()
            counts[index,1] += (bad & ~failed).count_nonzero()
            if limit:
                i,j = torch.where(lost)
                if len(i):
                    ratios,pairs = best[tag]
                    scores = torch.cat([ratios,dr[i,j]/dx[i,j]])
                    keep = scores.argsort(descending=True,stable=True)[:limit]
                    # Retain only the prefix after merging each block.
                    coords = torch.cat([pairs,torch.stack([i,j],1)+start])
                    best[tag] = scores[keep],coords[keep]

    n,before = total.tolist()
    out = {}
    for tag,(lost,rescued) in zip(tags,counts.tolist()):
        record = dict(pairs=n,before=before,after=before+lost-rescued,lost=lost,rescued=rescued)
        out[tag] = record,best[tag][1]
    return out
