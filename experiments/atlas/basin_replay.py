"""Re-evaluate the 32 fixed diffusion Quarter contacts under unrelated gates."""
from functools import lru_cache

import numpy as np
import torch

from island_replay import HERE,Lorenz,band,digest,readout,rows

TEST = 451177
_cache = {}


@lru_cache(maxsize=1)
def reference():
    cases = [r for r in rows(HERE/'results/island_replay.csv')
             if r['arm']=='quarter' and r['mode']=='diffusion' and int(r['test_seed'])==TEST]
    if (len(cases)!=32 or len({r['point'] for r in cases})!=32 or
            any(r['src']!=r['expert'] or r['dst']!=r['expert'] or
                not float(r['code_gap'])<1.e-10 for r in cases)):
        raise ValueError('Expected the 32 distinct Quarter Top1 witnesses')
    return cases


def oracle_for(ds,x,data_seed):
    # Reuse one verified integration across arms, never across data or projections.
    tracks = x.reshape(10,-1,x.size(-1)).cpu().double()
    key = (data_seed,getattr(ds,'train_seed',20261207),digest(ds.high),digest(tracks),
           digest(torch.as_tensor(ds.projection_matrix)))
    if key not in _cache:
        _cache.clear()
        _cache[key] = Lorenz(ds,tracks,TEST)
    return _cache[key]


@torch.no_grad()
def replay(net,ds,x,data_seed,seed,mode,arm):
    """Use heldout(ds,451177) and an eval model. The source expert is an ID only."""
    cases = [r for r in reference() if (int(r['data_seed']),int(r['seed']))==(data_seed,seed)]
    if not cases:
        raise ValueError('No matching Quarter reference')
    oracle = oracle_for(ds,x,data_seed)
    unit = 1/float((ds.high-ds.high.mean(0)).square().sum(1).mean().sqrt())
    result = []
    for r in cases:
        i,j = int(r['first']),int(r['second'])
        u,v = float(r['u']),float(r['v'])
        raw = np.stack([oracle.curve(i,True)(u),oracle.curve(j,True)(v)])
        pair = torch.from_numpy((raw-oracle.stats[0])/oracle.stats[1])@oracle.pr.T
        distance = float((pair[0]-pair[1]).norm())*unit
        if not abs(distance-float(r['distance']))<1.e-9:
            raise ValueError('Fixed physical pair changed')
        # Keep the archived hash as the ID even if platform rounding changes the last bit.
        point = digest(pair)
        if isinstance(net,torch.nn.Module):
            pair = pair.to(next(net.parameters(),pair))
        h,scores,errors,_ = readout(net,pair,unit)
        src,dst = scores.argmax(1).tolist()
        left,right = float(errors[0,src]),float(errors[1,dst])
        shared = bool(band(scores).all(0).any())
        separated = src!=dst and not shared
        accurate = max(left,right)<.05
        def gap(k):
            z = net.moe.experts[k].encoder(h)
            return float((z[0]-z[1]).norm())
        # Never subtract coordinates belonging to two different charts.
        a,b = gap(src),gap(dst)
        result.append(dict(data_seed=data_seed,seed=seed,test_seed=TEST,mode=mode,arm=arm,
                           source_mode=r['mode'],expert=int(r['expert']),first=i,second=j,u=u,v=v,
                           point=r['point'],replay_point=point,distance=distance,
                           physical_distance=float(np.linalg.norm(raw[0]-raw[1])),
                           src=src,dst=dst,distinct=int(src!=dst),shared=int(shared),
                           separated=int(separated),left=left,right=right,
                           left_ok=int(left<.05),right_ok=int(right<.05),accurate=int(accurate),
                           isolated=int(separated and accurate),src_gap=a,dst_gap=b,
                           code_gap=a if src==dst else ''))
    return result
