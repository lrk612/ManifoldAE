"""Independent remine, seam, reconstruction and sampling checks for moving charts."""
import argparse
import copy
import math

import torch

from arc_search import pack
from chord_check import generation
from connected_fit import inputs
from corridor_audit import audit
from coverage_probe import checkpoint
from pilot import OUT
from readout_eval import splits
from report import table
from ribbon_score import scores
from segment_contact import contact,subdivisions
from step_eval import arguments
from verify import encode


def restore(cfg,base,tag):
    state = checkpoint(OUT/cfg.models/tag/f'{cfg.name}.pth')
    if state['corridor']['start']!=cfg.start or state['corridor']['mode']!=tag:
        raise ValueError('Incorrect checkpoint or reference.')
    model = copy.deepcopy(base)
    model.load_state_dict(state['model'])
    for a,b in zip(base.autoencoder.encoder.parameters(),model.autoencoder.encoder.parameters()):
        if not torch.equal(a,b):
            raise ValueError('Different shared encoder.')
    return model.eval()


def coverage(net,points,scale):
    """A small mean error can hide a failure to cover individual observations."""
    errors,owner,used = [],[],[]
    for q in points.split(512):
        h = encode(net,q)
        s = net.moe.gate(h)
        y = torch.stack([net.autoencoder.decode(e(h)[0]) for e in net.moe.experts],1)
        errors.append((y-q[:,None]).square().mean(2).sqrt()*scale)
        owner.append(s.argmax(1,keepdim=True))
        used.append(s.amax(1,keepdim=True)-s<.5)
    error = torch.cat(errors)
    hard = error.gather(1,torch.cat(owner))
    mask = torch.cat(used)
    fail = error>.05
    return dict(uncovered=int((~mask|fail).all(1).sum()),bad_top=int((hard>.05).sum()),
                bad_member=int((mask&fail).sum()),worst_member=float(error[mask].max()),
                worst_top=float(hard.max()))


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    base,_,x,scale,ts,ds = inputs(cfg)
    nets = {t:restore(cfg,base,t) for t in cfg.modes}
    if cfg.sample:
        for seed in cfg.seeds:
            rows = generation(cfg,nets,ds,scale,ts,seed=seed)
            table(dest/f'{seed}.csv',[dict(seed=seed,**r) for r in rows])
        return
    unit = scale/math.sqrt(x.size(1))
    for name,path in splits(cfg,ds):
        path = path.double()
        data = subdivisions(pack([path])[2],8)
        items = []
        for tag,model in nets.items():
            model.double()
            row,_ = audit(model,x.double(),[path],scale,cfg.parts,cfg.buffer)
            r, = scores(dict(normal=model),path,x.double(),scale,ts)
            if row['changes']!=r['switches']:
                raise ArithmeticError('Switch count mismatch.')
            for unused in ('tag','gained_overlap','lost_overlap','switches'):
                del r[unused]
            seam = contact(model,*data,unit)
            check = coverage(model,path.flatten(0,1),scale)
            items.append(dict(row,tag=tag,split=name,**seam,**check))
            items[-1].update(r)
            print(name,tag,row['active'],seam['failed'],seam['valid'],flush=True)
        table(dest/f'{name}.csv',items)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True)
    p.add_argument('--modes',nargs='+',required=True)
    p.add_argument('--parts',type=int,default=4)
    p.add_argument('--buffer',type=float,default=.5)
    run(arguments(parser=p))
