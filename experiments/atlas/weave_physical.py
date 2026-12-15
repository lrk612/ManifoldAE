"""Re-solve the same Lorenz crossings independently of the routing policy."""
from functools import lru_cache

import numpy as np
import torch

from echo_gate import Echo
from echo_probe import diagnose
from flow_witness import evaluate,segment
from sector_split_eval import band
from weave_fit import POLICIES,scores


FIELDS = ('u','v','distance','code_gap','angle','decoded')


def physical(r):
    # The transverse angle bound implies the solver's weaker determinant test.
    # evaluate()['valid'] also checks the prior's margin, which is policy-specific.
    return (r['code_gap']<1.e-10 and r['angle']>1.e-4 and r['distance']>1.e-5 and
            r['decoded']<1.e-8 and all(1.e-6<r[c]<1-1.e-6 for c in 'uv'))


@torch.no_grad()
def verify(net,tracks,seed,radius,w,scale,params,k,cases):
    """Two ODE solves per seed pair. Test both endpoints of both solutions."""
    if isinstance(net.moe.gate,Echo) or set(params)!=set(POLICIES):
        raise ValueError('Expected the original gate and all calibrated policies')
    if not cases:
        return []
    stats = tracks.mean,tracks.sd
    project = tracks.projection
    unit = 1./float(radius)
    curve = lru_cache(maxsize=512)(segment)
    rows,points = [],[]
    for case in cases:
        initial = np.array([case['u'],case['v']],dtype=np.float64)
        row = {}
        valid = True
        for label,local in [('dense',False),('restart',True)]:
            paths = [curve(seed,int(case[c]),local) for c in ('first','second')]
            r = evaluate(net,k,paths,initial,stats,project.T,unit)
            row.update({label+'_'+f:float(r[f]) for f in FIELDS})
            valid = valid and physical(r)
            points.extend(p(r[c]) for p,c in zip(paths,'uv'))
        row['success'] = int(valid and all(abs(row['dense_'+c]-row['restart_'+c])<1.e-5 for c in 'uv'))
        rows.append(row)

    # Preserve [case, integration, endpoint] order in the shared scoring pass.
    x = torch.from_numpy((np.stack(points)-tracks.mean)/tracks.sd)@project
    prior,_,_,_,risk = diagnose(net,x,w,scale,radius)
    for policy in POLICIES:
        s = scores(prior,risk,params[policy])
        if not torch.isfinite(s).all():
            raise ArithmeticError('Nonfinite gate response')
        common = band(s)[:,k].reshape(-1,4).all(1).tolist()
        owners = (s.argmax(1)==k).reshape(-1,4).all(1).tolist()
        for row,inside,top in zip(rows,common,owners):
            row[policy+'_U'] = int(row['success'] and inside)
            row[policy+'_A'] = int(row['success'] and top)
    return rows
