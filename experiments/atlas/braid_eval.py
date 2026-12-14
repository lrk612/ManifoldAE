"""Recompute held-out crossings and seam metrics after changing local coordinates."""
import argparse
import copy
import math

import torch

from arc_orbit import orbits
from arc_search import collect,pack
from connected_fit import inputs
from corridor_eval import coverage,restore
from pact_common import Union,matched,points
from pact_members import compare,membership
from pact_report import MODES
from pilot import OUT
from readout_eval import splits
from report import table
from ribbon_score import scores
from segment_contact import contact,subdivisions
from step_eval import arguments
from step_overlap import overlap
from verify import encode


def check(reference,current):
    state = reference.state_dict()
    if state.keys()!=current.state_dict().keys():
        raise ValueError('Model structure changed.')
    for name,v in current.state_dict().items():
        if not name.startswith('moe.experts.') and not torch.equal(v,state[name]):
            raise ValueError('Unexpected update outside the experts at '+name)


def search_gate(cfg,base,reference):
    """Optionally reproduce the six-gate proposal region from pact_common."""
    if not cfg.search_gates:
        return reference.moe.gate
    ref = copy.copy(cfg)
    ref.models = cfg.search_gates
    gates = {m:restore(ref,base,m).double().moe.gate for m in MODES}
    check(reference.moe.gate,gates['unordered'])
    return Union(list(gates.values()))


def crossings(net,gate,x,buf,unit,orbit,parts):
    # Rebuild the candidate set for this encoder. Share only the screening gate.
    search = copy.deepcopy(net)
    search.moe.gate = gate
    cache,_ = collect(search,x,buf,unit,parts,.5)
    # Lorenz uses dense numerical trajectories before testing chart membership.
    q,k = points(net,cache,buf,unit,orbit)
    row = dict(parts=parts,pool=len(k),roots=0,owned_roots=0,far_roots=0,
               root_max_distance=0.,root_max_gap=0.)
    if not len(k):
        return row
    s,e = membership(net,q,unit)
    active = matched(s,e,k)[0]
    if not active.any():
        return row
    owned = (s.argmax(1).view(-1,2)==k[:,None]).all(1)
    dist = (q[::2]-q[1::2]).norm(dim=1)*unit
    h = encode(net,q)
    z = torch.stack([expert.encoder(h) for expert in net.moe.experts],1)
    codes = z[torch.arange(len(q),device=q.device),k.repeat_interleave(2)]
    gap = (codes[::2]-codes[1::2]).norm(dim=1)
    if not torch.isfinite(gap[active]).all() or not (dist[active]>1.e-5).all():
        raise ArithmeticError('Invalid crossing witnesses.')
    return dict(parts=parts,pool=len(k),roots=int(active.sum()),owned_roots=int((active&owned).sum()),
                far_roots=int((active&(dist>.01)).sum()),root_max_distance=float(dist[active].max()),
                root_max_gap=float(gap[active].max()))


@torch.no_grad()
def run(cfg):
    if cfg.sample or cfg.parts<1 or 'band' in cfg.modes or len(set(cfg.modes))!=len(cfg.modes):
        raise ValueError('Use distinct non-reference modes and a positive subdivision count.')
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    base,_,x,scale,ts,ds = inputs(cfg)
    x = x.double()
    unit = scale/math.sqrt(x.size(1))
    ref = copy.copy(cfg)
    ref.models = cfg.reference
    band = restore(ref,base,'band').double()
    gate = search_gate(cfg,base,band)
    nets = {'band':band}
    for tag in cfg.modes:
        nets[tag] = restore(cfg,base,tag).double()
        check(band,nets[tag])
    rows = []
    for split,path in splits(cfg,ds):
        path = path.double()
        buf = pack([path])
        data = subdivisions(buf[2],8)
        before = membership(band,buf[0],unit)
        orbit = orbits(ds,split,*buf[:2]) if cfg.name=='lorenz' else None
        for tag,net in nets.items():
            roots = crossings(net,gate,x,buf,unit,orbit,cfg.parts)
            frame, = scores(dict(normal=net),path,x,scale,ts)
            seam = contact(net,*data,unit)
            if frame['switches']!=seam['switches']:
                raise ArithmeticError('Changed switches.')
            for name in ('tag','gained_overlap','lost_overlap','switches'):
                del frame[name]
            change = compare(before,membership(net,buf[0],unit))
            if change['member_raw_lost'] or change['member_raw_gained']:
                raise ArithmeticError('Chart support changed.')
            cov = coverage(net,buf[0],scale)
            dual = overlap(net,buf[0])
            dual['grid_outside'] = dual.pop('outside')
            rows.append(dict(split=split,tag=tag,**roots,**frame,**seam,**cov,**change,**dual))
            print(split,tag,roots['roots'],seam['failed'],cov['uncovered'],flush=True)
    table(dest/'readout.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True)
    p.add_argument('--reference',required=True)
    p.add_argument('--modes',nargs='+',required=True)
    p.add_argument('--search-gates')
    p.add_argument('--parts',type=int,default=4)
    run(arguments(parser=p))
