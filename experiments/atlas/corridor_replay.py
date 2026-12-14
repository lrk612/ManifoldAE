"""Separate the effect of training from the subsequent affine readout projection."""
import argparse
import copy
import math

import torch

from arc_search import pack
from connected_fit import inputs
from corridor_align import Chords,prepare
from corridor_dual import correct
from corridor_eval import coverage,restore
from coverage_probe import checkpoint
from guard import fit
from pilot import OUT
from project_last import repair
from readout_eval import splits
from report import rows,table
from ribbon_score import scores
from scale_data import training
from segment_contact import contact,subdivisions
from step_eval import arguments


def replay(cfg,base,x,ts,scale):
    init = restore(cfg,base,cfg.init)
    runs = [v.to(x) for v in training(cfg,x,tracks_only=True)]
    points = prepare(runs)
    summary = rows(OUT/cfg.finished/'train.csv')
    models,logs = {},[]
    sweeps = rows(OUT/cfg.finished/'sweeps.csv')
    cfg.mode = 'normal'
    for rec in summary:
        tag = rec['tag']
        source,policy = tag.split('_')
        if source!=cfg.init:
            raise ValueError('Wrong upstream model.')
        final = checkpoint(OUT/cfg.finished/tag/f'{cfg.name}.pth')['model']
        raw = copy.deepcopy(init)
        if tag=='grow_none':
            group = cfg.start.split('/')[1]
            raw.load_state_dict(checkpoint(OUT/f'normalG/{group}/normal/{cfg.name}.pth')['model'])
        elif int(rec['remaining']) or not int(next(r for r in sweeps if r['tag']==tag)['remaining']):
            # A discarded or inactive projection leaves all parameters unchanged.
            raw.load_state_dict(final)
        else:
            pair = None if policy=='none' else Chords(raw,points,scale/math.sqrt(x.size(1)),
                                                     cfg,policy=='align')
            fit(raw,x,ts,cfg,pairs=pair)
        after = copy.deepcopy(raw)
        check = repair(after,x,ts)
        # Pair the three readouts on the replay itself, even if the fit differs by roundoff.
        diffs = {k:float((p.cpu()-final[k]).abs().max()) for k,p in after.state_dict().items()}
        delta = max(diffs.values())
        if delta:
            print('replay deviations',tag,sorted(diffs.items(),key=lambda v:-v[1])[:5],flush=True)
            models[tag,'standard'] = after.double().eval()
        if any(v for k,v in diffs.items() if k.startswith(('moe.gate.','autoencoder.encoder.'))):
            raise ArithmeticError('Replayed gate mismatch.')
        dual = copy.deepcopy(raw)
        log = correct(dual,x,ts)
        log.update(tag=tag,initial=check[0]['remaining'],old_left=check[-1]['remaining'],
                   old_trial=check[-1]['change'],delta=delta)
        logs.append(log)
        print('replay',tag,log,flush=True)
        for mode,model in [('raw',raw),('dual',dual)]:
            models[tag,mode] = model.double().eval()
    return models,logs


def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    net,_,x,scale,ts,ds = inputs(cfg)
    models,log = replay(cfg,net,x,ts,scale)
    table(dest/'repair.csv',log)
    unit = scale/math.sqrt(x.size(1))
    items = []
    with torch.no_grad():
        for split,path in splits(cfg,ds):
            path = path.double()
            data = subdivisions(pack([path])[2],8)
            for (tag,mode),model in models.items():
                r, = scores(dict(normal=model),path,x.double(),scale,ts)
                r.update(tag=tag,mode=mode,split=split)
                seam = contact(model,*data,unit)
                if r['switches']!=seam['switches']:
                    raise ValueError('Changed gate.')
                r.update(seam)
                r.update(coverage(model,path.flatten(0,1),scale))
                items.append(r)
            print(split,flush=True)
    table(dest/'readout.csv',items)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--finished',required=True)
    p.add_argument('--models',required=True)
    p.add_argument('--init',choices=('grow','across'),required=True)
    p.add_argument('--steps',type=int,default=5000)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--seed',type=int,default=1)
    run(arguments(parser=p))
