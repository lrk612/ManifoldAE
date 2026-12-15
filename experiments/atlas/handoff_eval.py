"""Check point and arc assignment, replacement safety, seams and domain connectivity."""
import math

import torch

from arc_orbit import orbits
from arc_search import pack
from chart_boundary import branches,locate
from connected_fit import inputs
from corridor_eval import coverage,restore
from handoff_graph import graph_rows
from handoff_roots import common,compare,models,search
from handoff_sample import parser
from handoff_split import mapping
from pact_members import membership,masks
from pilot import OUT
from readout_eval import splits
from report import table
from ribbon_score import scores
from segment_contact import brackets,contact,subdivisions
from segment_eval import member
from step_eval import arguments
from step_overlap import overlap
from verify import encode


def frames(original,net,x,unit):
    s,e = membership(net,x,unit)
    parent = mapping(net)
    s0,e0 = original
    raw,live = masks(s,e)
    old,usable = masks(s0,e0)
    after = torch.zeros_like(s0).scatter_add_(1,parent.expand(len(x),-1),raw.to(s0))>0
    active = live.any(1)
    prev = usable.any(1)
    top = s.argmax(1)
    moved = parent[top]!=s0.argmax(1)
    accuracy = e.gather(1,top[:,None])[:,0]<=.05
    return dict(old_members=int(old.sum()),parent_lost=int((old&~after).sum()),
                parent_gained=int((after&~old).sum()),lost_frames=int((prev&~active).sum()),
                recovered_frames=int((active&~prev).sum()),moved=int(moved.sum()),
                moved_bad=int((moved&~accuracy).sum()))


def seam_detail(net,data,unit,total):
    """Separate transitions within a parent from transitions across parents."""
    values,vel = data
    def gate(x):
        return net.moe.gate(encode(net,x))
    labels = torch.cat([gate(v).argmax(1) for v in values.flatten(0,1).split(1024)])
    pair,sub,_ = brackets(values,vel,labels.view(values.shape[:2]))
    q,_,ok,_ = locate(gate,sub,pair,'hermite')
    q,pair = q[ok],pair[ok]
    old = mapping(net)[pair]
    sibling = (old[:,0]==old[:,1])[:,None]
    y = branches(net,q,pair)
    inside = member(net,y.flatten(0,1),pair.repeat_interleave(2,0)).view(-1,2)
    bad = (y-q[:,None]).norm(dim=2)*unit>.05
    fail = bad|~inside
    if len(q)!=total['valid'] or int(fail.sum())!=total['failed']:
        raise ArithmeticError('Inconsistent directional counts.')
    return dict(internal=int(sibling.sum()),internal_failed=int((sibling&fail).sum()),
                external_failed=int((~sibling&fail).sum()))


@torch.no_grad()
def run(cfg,inspect=None):
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    base,_,x,scale,ts,ds = inputs(cfg)
    unit = scale/math.sqrt(x.size(1))
    bank = models(cfg,base,restore(cfg,base,cfg.parent))
    for m in bank.values():
        m.double()
    probe = search(cfg,base,bank)
    x = x.double()
    rows,graphs,roots = [],[],[]
    for key,path in splits(cfg,ds):
        path = path.double()
        buf = pack([path])
        orbit = orbits(ds,key,*buf[:2]) if cfg.name=='lorenz' else None
        q,k = common(bank,probe,x,buf,unit,orbit)
        batch = compare(bank,q,k,unit)
        roots.extend(dict(split=key,**r) for r in batch)
        print(key,'crossings',[(r['tag'],r['after'],r['accepted']) for r in batch if not r['cutoff']],flush=True)
        graphs.extend(dict(split=key,**r) for r in graph_rows(bank,buf))
        data = subdivisions(buf[2],8)
        if inspect is not None:
            inspect(key,bank,buf,q,k,data,unit,dest)
        old = membership(bank['base'],buf[0],unit)
        for tag,net in bank.items():
            if cfg.fitted_only and not tag.endswith('_fit') and tag!='base':
                continue
            row, = scores(dict(normal=net),path,x,scale,ts)
            seam = contact(net,*data,unit)
            if row['switches']!=seam['switches']:
                raise ArithmeticError('Inconsistent switches.')
            for field in ('tag','switches','gained_overlap','lost_overlap'):
                del row[field]
            extra = seam_detail(net,data,unit,seam)
            change = frames(old,net,buf[0],unit)
            cov = coverage(net,buf[0],scale)
            dual = overlap(net,buf[0])
            dual['grid_outside'] = dual.pop('outside')
            rows.append(dict(split=key,tag=tag,**row,**seam,**extra,**cov,**dual,**change))
            print(key,tag,seam['failed'],seam['valid'],cov['uncovered'],row['soft'],flush=True)
        for label,records in [('readout',rows),('roots',roots),('graph',graphs)]:
            table(dest/(label+'.csv'),records)


if __name__=='__main__':
    p = parser()
    p.add_argument('--search-gates',required=True)
    run(arguments(parser=p))
