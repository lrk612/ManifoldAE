"""Vary only the child margin at fixed switches, reconstructions and root pairs."""
import math

import torch

from arc_orbit import orbits
from arc_search import pack
from chart_boundary import branches,locate
from connected_fit import inputs
from corridor_eval import restore
from handoff_roots import common,models,search
from handoff_sample import parser
from handoff_split import PEAK,mapping
from pilot import OUT
from readout_eval import splits
from report import table
from segment_contact import brackets,subdivisions
from step_eval import arguments
from verify import encode


def margins(model,x):
    h = encode(model,x)
    parent = model.moe.gate.parent(h)[:,mapping(model)]
    deficit = parent.amax(1,keepdim=True)-parent
    penalty = parent-model.moe.gate(h)
    return deficit,penalty


def direction_failures(bad,deficit,penalty,factor):
    """A zero factor evaluates only the parent-domain lower bound."""
    inside = (deficit+factor*penalty<.5).all(1)
    excluded = (deficit>=.5).any(1)
    child = ~inside&~excluded
    return dict(inaccurate=int(bad.sum()),accurate_parent_exit=int((~bad&excluded).sum()),
                accurate_child_exit=int((~bad&child).sum()),failed=int((bad|~inside).sum()))


def audit(model,q,k,ties,unit):
    p,pair = ties
    parent = mapping(model)
    internal = (parent[pair[:,0]]==parent[pair[:,1]]).repeat_interleave(2)
    y = branches(model,p,pair).flatten(0,1)
    bad = (y-p.repeat_interleave(2,0)).norm(dim=1)*unit>.05
    a,b = [v.gather(1,pair.repeat_interleave(2,0)) for v in margins(model,y)]
    d,z = margins(model,q)
    for factor in (0.,.125,.25,.5,1.,2.):
        live = (d+factor*z<.5)
        shared = live[::2]&live[1::2]&(parent[None]==k[:,None])
        hits = shared.any(1)
        for role,mask in [('internal',internal),('external',~internal)]:
            yield dict(factor=factor,role=role,n=int(mask.sum()),after=int(hits.sum()),
                       copies=int(shared.sum()),**direction_failures(bad[mask],a[mask],b[mask],factor))


def switches(model,data):
    values,vel = data
    def gate(x):
        return model.moe.gate(encode(model,x))
    labels = torch.cat([gate(v).argmax(1) for v in values.flatten(0,1).split(1024)])
    pair,sub,_ = brackets(values,vel,labels.view(values.shape[:2]))
    p,_,ok,_ = locate(gate,sub,pair,'hermite')
    return p[ok],pair[ok]


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    base,_,x,scale,_,ds = inputs(cfg)
    unit = scale/math.sqrt(x.size(1))
    bank = models(cfg,base,restore(cfg,base,cfg.parent))
    for m in bank.values():
        m.double()
    probe = search(cfg,base,bank)
    rows = []
    for key,path in splits(cfg,ds):
        buf = pack([path.double()])
        orbit = orbits(ds,key,*buf[:2]) if cfg.name=='lorenz' else None
        q,k = common(bank,probe,x.double(),buf,unit,orbit)
        data = subdivisions(buf[2],8)
        for mode in PEAK:
            tag = mode+'_fit'
            net = bank[tag]
            ties = switches(net,data)
            batch = list(audit(net,q,k,ties,unit))
            rows.extend(dict(split=key,tag=tag,**r) for r in batch)
            print(key,tag,[(r['after'],r['failed']) for r in batch if r['role']=='internal'],flush=True)
    table(dest/'margins.csv',rows)


if __name__=='__main__':
    p = parser()
    p.set_defaults(modes=('base',*PEAK))
    p.add_argument('--search-gates',required=True)
    run(arguments(parser=p))
