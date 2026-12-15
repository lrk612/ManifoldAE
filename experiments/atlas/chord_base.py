"""Independent Lorenz trajectories, projections and matched Phase 1 initializations."""
import argparse
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import torch

import learn
from ability_fit import train_gate
from flow_witness import integrate,starts
from holdout import neighborhood
from join_train import fit
from origin_charts import read
from origin_fit import digest, fit as pretrain
from pilot import OUT,load,prepare,save_state
from report import table
from manifolds.run import leading_std


def observations(raw,projection,draw):
    # Only data synthesis and evaluation use the states, times or projection.
    mean,sd = raw.mean((0,1)),raw.std((0,1))
    xyz = ((raw-mean)/sd).astype(np.float32)
    idx = np.random.default_rng(draw).choice(xyz.size//3,5000,replace=False)
    low = torch.from_numpy(xyz.reshape(-1,3)[idx])
    matrix = np.linalg.qr(np.random.default_rng(projection).normal(size=(64,3)))[0].astype(np.float32)
    return SimpleNamespace(high=low@torch.from_numpy(matrix.T),low=low,
                           trajectories=xyz,projection_matrix=matrix,
                           project_down=lambda p:p@matrix,stats=(mean,sd),
                           system='lorenz',high_dim=64)


@lru_cache(maxsize=2)
def dataset(data_seed):
    if data_seed==1:
        return prepare('lorenz',1)[0]
    if data_seed<2 or data_seed==20261207:
        raise ValueError('Use an independent training seed')
    raw = np.stack([integrate(a).y.T for a in starts(data_seed,16)])
    ds = observations(raw,data_seed+10000,data_seed+20000)
    ds.train_seed = data_seed
    return ds


def path(root,data_seed,seed,mode):
    return f'{root}/d{data_seed}/{mode}/s{seed}'


def global_ck(root,data_seed,seed,mode):
    tag = f'{root}/d{data_seed}'
    if data_seed==1:
        tag = 'crossFlow/global' if mode=='diffusion' else 'joinClean'
    return read(tag,'lorenz',mode,seed,data_seed)


def initial(root,data_seed,seed,mode,device):
    tag = path(root,data_seed,seed,mode)+'/initial'
    if data_seed==1:
        base = 'crossFlow/start' if mode=='diffusion' else 'joinClean'
        tag = f'{base}/transfer/{mode}/s{seed}'
    return load('lorenz',tag,device).eval().requires_grad_(False)


def train(root,data_seed,seed,mode,device):
    if data_seed==1:
        raise ValueError('The original models are read only')
    tag = path(root,data_seed,seed,mode)
    folder = OUT/tag
    if folder.exists():
        raise FileExistsError(folder)
    ds = dataset(data_seed)
    x = ds.high
    cfg = SimpleNamespace(tag=f'{root}/d{data_seed}',mode=mode,seed=seed,
                          data_seed=data_seed,device=device,batch=256,steps=100000)
    pretrain('lorenz',cfg,observations=x)
    ck = global_ck(root,data_seed,seed,mode)
    if ck['meta']['observations']!=digest(x):
        raise ValueError('Training data changed')
    nn = neighborhood(x.numpy(),2)[0]
    args = learn.arguments([tag+'/initial','lorenz','--endpoint-only','--device',device,
                            '--seed',str(seed),'--factor','4','--align','.5','--nn',str(nn)])
    args.pair_nn = 40
    ts = (1/(1+leading_std(x))).item()
    learn.train('lorenz',args,data_seed=data_seed,initial=ck['model'],observations=(x,ts,2))
    net = initial(root,data_seed,seed,mode,device)
    for k,v in net.autoencoder.state_dict().items():
        if not k.startswith('decoder.') and not torch.equal(v.cpu(),ck['model'][k]):
            raise ValueError('Transferred encoder changed')
    pts = x.to(device).contiguous()
    gate = train_gate(net,pts,seed,'set',.05)
    trained = fit(net,pts,seed,'difference')
    if (gate['new']!=trained['gate'] or trained['observations']!=digest(x)
            or gate['observations']!=digest(x)):
        raise ValueError('Mismatched gate or observations')
    save_state(folder/'base.pth',dict(model=net.state_dict(),seed=seed,mode=mode,data_seed=data_seed))
    meta = dict(ck['meta'],projection=digest(torch.from_numpy(ds.projection_matrix)),
                trajectories=digest(torch.from_numpy(ds.trajectories)),nn=nn,ts=ts,
                expert_steps=args.steps,gate_steps=gate['steps'],fit_steps=trained['steps'],
                gate=trained['gate'],edges=trained['edges'],failed=gate['new_failed'])
    table(folder/'base.csv',[meta])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root')
    p.add_argument('--data-seed',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--mode',choices=('diffusion','clean'),required=True)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    train(**vars(p.parse_args()))
