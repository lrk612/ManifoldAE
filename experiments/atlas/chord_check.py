"""Compare fixed-domain refinements on paired held-out trajectories and initial noise."""
import argparse
import copy
from pathlib import Path

import numpy as np
from scipy.io import loadmat
import torch

from pilot import OUT, ROOT
from connected_fit import inputs
from coverage_probe import checkpoint, pde
from flow_test import heldout
from held_pairs import check
from joint_eval import evaluate
from transition_check import transition_check
from pde_transfer import even
from pde.evaluate import sample, generation_distance, SAMPLES as FIELD_SAMPLES
from core import phase2
from manifolds.evaluate import wasserstein_distance
from manifolds.run import EVAL_SEED, SAMPLES, prepare
from report import table


def bursts(raw,span,dt):
    """Use complete perturbed runs from the test interval, never the training pool."""
    mat = loadmat(raw/'ksdataBurstingDynamics.mat',variable_names=('udata','t'))
    t = mat['t'].reshape(-1,21)
    if not np.allclose(np.diff(t,axis=1),dt):
        raise ValueError('Invalid burst time grid.')
    start = 3*np.arange(len(t))
    take = (start>=span[0])&(start+round(1.5/dt)<span[1])
    if not take.any():
        raise ValueError('No complete test bursts.')
    runs = mat['udata'].T.reshape(len(t),21,-1)[take]
    return torch.from_numpy(runs.astype(np.float32))


def splits(cfg,ds):
    if cfg.name=='lorenz':
        for seed in cfg.seeds:
            yield str(seed),heldout(ds,seed).to(cfg.device)
    else:
        data = pde.load_data('ks')
        stats = checkpoint(cfg.source/'log/ks/x64_z64/seed1/normalization.pth')
        if not torch.equal(ds.cpu(),(data['test']-stats['center'])/stats['scale']):
            raise ValueError('Normalization mismatch.')
        if cfg.bursts:
            tracks = bursts(pde.RAW,data['split_ranges']['test'],data['dt'])
            yield 'bursts',((tracks-stats['center'])/stats['scale']).to(ds)
            return
        yield 'standard',ds
        val = (data['val']-stats['center'])/stats['scale']
        yield 'suffix',torch.cat([val.to(ds),ds],1)


def generation(cfg,models,ds,scale,ts,*,seed=None):
    if cfg.name=='ks':
        truth = even(even(ds.flatten(0,1),1000),FIELD_SAMPLES)
        shape,default = truth.shape,20261129
    else:
        truth = prepare('lorenz',1)[2].numpy()
        shape,default = (SAMPLES,ds.projection_matrix.shape[0]),EVAL_SEED
    seed = default if seed is None else seed
    noise = torch.randn(shape,generator=torch.Generator().manual_seed(seed)).to(cfg.device)
    rows = []
    for tag,net in models.items():
        row = dict(name=cfg.name,K=net.moe.n_experts,tag=tag)
        for key,hard in [('soft_w1',False),('hard_w1',True)]:
            if cfg.name=='ks':
                pred,_ = sample(net,noise,ts,hard)
                row[key] = generation_distance(truth,pred)*scale
            else:
                pred,_,_ = phase2.sample(net,ds,num_samples=SAMPLES,steps=100,
                                         t_speciation=ts,hard=hard,initial_noise=noise)
                row[key] = wasserstein_distance(truth,ds.project_down(pred.cpu().numpy()))
        rows.append(row)
    return rows


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    if any((dest/f'{key}.csv').exists() for key in ('tests','pairs','samples')):
        raise FileExistsError(dest)
    dest.mkdir(parents=True,exist_ok=True)
    ref,_,x,scale,ts,ds = inputs(cfg)
    models = {}
    for tag in cfg.models:
        ck = checkpoint(OUT/tag/f'{cfg.name}.pth')
        for key,value in ref.state_dict().items():
            if not key.startswith(('moe.experts.','autoencoder.decoder.')):
                if not torch.equal(value.cpu(),ck['model'][key].cpu()):
                    raise ValueError(f'{tag} changed the encoder or gate at {key}.')
        models[tag] = copy.deepcopy(ref)
        models[tag].load_state_dict(ck['model'])
    tests,pairs = [],[]
    for split,tracks in splits(cfg,ds):
        for row in evaluate(cfg.name,models,tracks,scale,x,2):
            tag = row['tag']
            model = models[tag]
            metrics = transition_check(model,tracks,scale)
            if metrics.pop('switch_count')!=row['switches']:
                raise ValueError('Inconsistent switch set.')
            results = list(check(copy.deepcopy(model).double(),x.double(),tracks.flatten(0,1).double()))
            pairs.extend(dict(name=cfg.name,K=row['K'],tag=tag,split=split,**r) for r in results)
            bad = [sum(r[k+'_bad'] for r in results) for k in ('train','test','cross')]
            print(tag,split,'bad',bad,'neighbourhood',row['actual_bad'],flush=True)
            tests.append(dict(split=split,**row,**metrics))
    table(dest/'tests.csv',tests)
    table(dest/'pairs.csv',pairs)
    if cfg.sample:
        table(dest/'samples.csv',generation(cfg,models,ds,scale,ts))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=['ks','lorenz'])
    p.add_argument('tag')
    p.add_argument('start')
    p.add_argument('models',nargs='+')
    p.add_argument('--seeds',type=int,nargs='+',default=[20261215,20261216])
    p.add_argument('--device',default='cuda')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--sample',action='store_true')
    p.add_argument('--bursts',action='store_true',help='Replace the KS splits by test perturbations.')
    torch.set_num_threads(1)
    run(p.parse_args())
