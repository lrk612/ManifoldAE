"""Paired transfer checks for a change to the last shared decoder layer only."""
import argparse
import copy
from pathlib import Path

import torch

from pilot import OUT,ROOT
from chord_check import bursts,generation
from connected_fit import inputs
from core.phase2 import sampling_prediction
from coverage_probe import checkpoint,pde
from flow_test import heldout
from held_pairs import check
from joint_eval import evaluate
from report import table
from transition_check import transition_check
from verify import encode


def splits(cfg,ds):
    if cfg.name=='lorenz':
        for seed in cfg.seeds:
            yield str(seed),heldout(ds,seed).to(cfg.device)
        return
    data = pde.load_data('ks')
    stats = checkpoint(cfg.source/'log/ks/x64_z64/seed1/normalization.pth')
    if not torch.equal(ds.cpu(),(data['test']-stats['center'])/stats['scale']):
        raise ValueError('KS test normalization mismatch.')
    yield 'standard',ds
    for part,split in [('test','bursts'),('val','val_bursts')]:
        tracks = bursts(pde.RAW,data['split_ranges'][part],data['dt'])
        yield split,((tracks-stats['center'])/stats['scale']).to(ds)


def candidates(cfg,ref):
    models = {'base':ref}
    prefix = f'autoencoder.decoder.{len(ref.autoencoder.decoder)-1}.'
    allowed = {prefix+'weight',prefix+'bias'}
    original = {k:v.cpu() for k,v in ref.state_dict().items()}
    if not allowed.issubset(original):
        raise ValueError('Expected a shared affine readout.')
    for mode in cfg.modes:
        if mode in models:
            raise ValueError(f'Duplicate model {mode}.')
        state = checkpoint(OUT/cfg.tag/mode/f'{cfg.name}.pth')['model']
        for k,v in original.items():
            if k not in allowed and not torch.equal(v,state[k]):
                raise ValueError(f'{mode} changed frozen parameter {k}.')
        model = copy.deepcopy(ref)
        model.load_state_dict(state)
        models[mode] = model.eval()
    return models


@torch.no_grad()
def agreement(models,tracks,ts):
    """Check the production mixture and unchanged charts on the complete split."""
    maxima = {tag:tracks.new_zeros(()) for tag in models}
    for x in tracks.flatten(0,1).split(512):
        for tag,net in models.items():
            h = encode(net,x)
            logits = net.moe.gate(h)
            f,z = zip(*(expert(h) for expert in net.moe.experts))
            z = torch.stack(z,1)
            if tag=='base':
                g0,z0 = logits,z
            elif not torch.equal(logits,g0) or not torch.equal(z,z0):
                raise ValueError(f'{tag} changed routing scores or chart coordinates.')
            w = logits.softmax(1)
            y = net.autoencoder.decode(torch.stack(f,1).flatten(0,1)).unflatten(0,w.shape)
            expected = (w[:,:,None]*y).sum(1)
            pred,p = sampling_prediction(net,.99*x,x.new_full((len(x),1),.99),ts)
            if p is None or not torch.equal(p,w) or not torch.allclose(pred,expected,atol=1e-5,rtol=1e-5):
                raise ArithmeticError(f'{tag} failed the explicit Soft check.')
            maxima[tag] = torch.maximum(maxima[tag],(pred-expected).abs().max())
    return {tag:float(err) for tag,err in maxima.items()}


@torch.no_grad()
def run(cfg):
    dest = OUT/(cfg.dest or cfg.tag)
    if any((dest/f'{key}.csv').exists() for key in ('tests','pairs','samples')):
        raise FileExistsError(dest)
    dest.mkdir(exist_ok=True,parents=True)
    ref,_,x,scale,ts,ds = inputs(cfg)
    models = candidates(cfg,ref)
    tests,pairs = [],[]
    for split,tracks in splits(cfg,ds):
        diff = agreement(models,tracks,ts)
        for row in evaluate(cfg.name,models,tracks,scale,x,2):
            tag = row['tag']
            model = models[tag]
            metrics = transition_check(model,tracks,scale)
            if metrics.pop('switch_count')!=row['switches'] or row['retained']!=row['fixed'] or row['added']:
                raise ValueError('Inconsistent switch set.')
            result = list(check(copy.deepcopy(model).double(),x.double(),tracks.flatten(0,1).double()))
            pairs.extend(dict(name=cfg.name,K=row['K'],tag=tag,split=split,**r) for r in result)
            bad = [sum(r[k+'_bad'] for r in result) for k in ('train','test','cross')]
            print(tag,split,'bad',bad,'neighbourhood',row['actual_bad'],'soft_check',diff[tag],flush=True)
            tests.append(dict(split=split,**row,**metrics,soft_check=diff[tag]))
    table(dest/'tests.csv',tests)
    table(dest/'pairs.csv',pairs)
    if cfg.sample:
        table(dest/'samples.csv',generation(cfg,models,ds,scale,ts))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=('ks','lorenz'))
    p.add_argument('tag')
    p.add_argument('start')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--modes',nargs='+',default=['value','branch','frozen','full','robust'])
    p.add_argument('--seeds',type=int,nargs='+',default=[20261219,20261220])
    p.add_argument('--dest')
    p.add_argument('--sample',action='store_true')
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(p.parse_args())
