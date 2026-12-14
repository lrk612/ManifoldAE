"""Cross gates and experts, then confirm screened intersections on held-out flow."""
import argparse
import copy
import math

import torch

from arc_orbit import orbits
from arc_search import collect,pack
from connected_fit import inputs
from corridor_audit import describe,track_ids
from corridor_eval import coverage,restore
from corridor_probe import pair_summary
from coverage_probe import checkpoint
from core.model import BottleneckNet
from pilot import OUT,ROOT
from readout_eval import splits
from report import table
from ribbon_score import scores
from segment_contact import contact,subdivisions
from step_eval import arguments
from verify import encode


def calibrate(s,target):
    """Match total non-winning memberships using one scalar on training data only."""
    if s.shape!=target.shape or s.ndim!=2:
        raise ValueError('Unmatched training logits.')
    def gaps(a):
        return (a.amax(1,keepdim=True)-a).sort(1).values[:,1:].flatten()
    n = int((gaps(target)<.5).sum())
    v = gaps(s).sort().values
    if not 0<n<len(v) or v[n]<=v[n-1]:
        raise ValueError('No strict dividing threshold.')
    return 1./(v[n]+v[n-1])


def models(cfg,base,x):
    nets = {t:restore(cfg,base,t).double() for t in ('start','receiver','high','random','low')}
    old,fit = nets['start'],nets['high']
    def mix(source,router):
        net = copy.deepcopy(source)
        net.moe.gate.load_state_dict(router.moe.gate.state_dict())
        return net
    nets['gate'] = mix(old,fit)
    nets['experts'] = mix(fit,old)
    h = encode(old,x)
    factor = calibrate(old.moe.gate(h),fit.moe.gate(h))
    soft = copy.deepcopy(old)
    soft.moe.gate.expert_embeddings.mul_(factor)
    nets['temperature'] = soft
    def count(net):
        z = net.moe.gate(h)
        return int((z.amax(1,keepdim=True)-z<.5).sum())-len(z)
    if count(soft)!=count(fit):
        raise ArithmeticError('Unmatched training overlap.')
    diff = max(float((a-b).abs().max()) for a,b in
               zip(nets['receiver'].moe.experts.parameters(),fit.moe.experts.parameters()))
    print('receiver deviation',diff,'factor',float(factor),flush=True)
    meta = {tag:dict(factor=float(factor) if tag=='temperature' else 1.,
                     deviation=diff,train_extra=count(net)) for tag,net in nets.items()}
    return nets,meta


@torch.no_grad()
def run(cfg,prepare=models,compare=None):
    folder = OUT/cfg.tag
    folder.mkdir(parents=True,exist_ok=False)
    base,_,x,scale,ts,ds = inputs(cfg)
    x = x.double()
    unit = scale/math.sqrt(x.size(1))
    nets,meta = prepare(cfg,base,x)
    if cfg.name=='lorenz':
        phase = BottleneckNet(x.size(1))
        phase.load_state_dict(checkpoint(ROOT/'log/lorenz/x64_z64/seed1/model.pth'))
        phase.to(x.device).double().eval()
    result = []
    for split,path in splits(cfg,ds):
        path = path.double()
        buf = pack([path])
        data = subdivisions(buf[2],8)
        if cfg.name=='lorenz':
            orbit = orbits(ds,split,*buf[:2])
        for tag,net in nets.items():
            cache,_ = collect(net,x,buf,unit,4,.5)
            row = describe(net,buf,cache,unit,track_ids([path]))
            witness = [] if compare is not None else None
            if cfg.name=='lorenz':
                r = pair_summary(net,phase,buf,cache,orbit,x,unit,witness=witness)
                if r['starts']!=row['active']:
                    raise ArithmeticError('Different candidate counts.')
                row.update(continuous=r['confirmed'],flow_top=r.get('owned',0))
            score, = scores(dict(normal=net),path,x,scale,ts)
            seam = contact(net,*data,unit)
            if row['changes']!=score['switches'] or row['changes']!=seam['switches']:
                raise ArithmeticError('Changed switches.')
            for key in ('tag','gained_overlap','lost_overlap','switches'):
                del score[key]
            check = coverage(net,buf[0],scale)
            if row['K']!=score.pop('K') or row['n']!=score.pop('n'):
                raise ArithmeticError('Mismatched case or frame count.')
            if compare is not None:
                row.update(compare(net,tag,buf,cache,witness,unit,row))
            result.append(dict(split=split,tag=tag,**meta[tag],**row,**check,**score,**seam))
            print(split,tag,row['active'],row.get('continuous'),seam['failed'],flush=True)
    table(folder/'swap.csv',result)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True)
    run(arguments(parser=p))
