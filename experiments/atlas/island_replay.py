"""Replay the saved worst Top1 pair per Quarter chart. Evaluation only."""
from pathlib import Path

import numpy as np
import torch

from join_collision import Lorenz
from origin_fit import digest
from pilot import HERE
from report import rows
from sector_split_eval import band,readout


@torch.no_grad()
def replay(ds,tracks,models,data_seed,seed,mode,test_seed=451177,reference=None):
    """Hold the physical points fixed across methods, without searching for new roots."""
    if 'quarter' not in models:
        raise ValueError('Quarter is required to validate the original contacts')
    if reference is None:
        reference = HERE/'results/chord_transfer_margin_charts.csv'
    if isinstance(reference,(str,Path)):
        reference = rows(Path(reference))
    key = dict(data_seed=data_seed,seed=seed,mode=mode,test_seed=test_seed)
    cases = [r for r in reference if r['arm']=='quarter' and str(r['confirmed'])=='1'
             and all(str(r[k])==str(v) for k,v in key.items())]
    if not cases:
        return []
    oracle = Lorenz(ds,tracks,test_seed)
    unit = 1/float((ds.high-ds.high.mean(0)).square().sum(1).mean().sqrt())
    result = []
    for r in cases:
        # Bare first/second refer to the worst candidate pair, possibly not Top1.
        i,j = int(r['top_first']),int(r['top_second'])
        u,v = float(r['restart_u']),float(r['restart_v'])
        k = int(r['expert'])
        raw = np.stack([oracle.curve(i,True)(u),oracle.curve(j,True)(v)])
        x = torch.from_numpy((raw-oracle.stats[0])/oracle.stats[1])@oracle.pr.T
        distance = float((x[0]-x[1]).norm())*unit
        if not abs(distance-float(r['restart_distance']))<1.e-9:
            raise ValueError(f'Quarter distance changed for chart {k}')
        pair = dict(**key,expert=k,first=i,second=j,u=u,v=v,point=digest(x),distance=distance)
        for arm,net in models.items():
            h,scores,errors,_ = readout(net,x,unit)
            src,dst = scores.argmax(1).tolist()
            a,b = float(errors[0,src]),float(errors[1,dst])
            shared = bool(band(scores).all(0).any())
            separated = src!=dst and not shared
            gap = ''  # Coordinates from different charts are not directly comparable.
            if src==dst:
                z = net.moe.experts[src].encoder(h)
                gap = float((z[0]-z[1]).norm())
            if arm=='quarter' and not (src==dst==k and gap<1.e-10
                                       and abs(gap-float(r['restart_code_gap']))<1.e-10):
                raise ValueError(f'Quarter Top1 collision changed for chart {k}')
            result.append(dict(**pair,arm=arm,src=src,dst=dst,left=a,right=b,code_gap=gap,
                               shared=int(shared),separated=int(separated),
                               isolated=int(separated and max(a,b)<.05)))
    return result
