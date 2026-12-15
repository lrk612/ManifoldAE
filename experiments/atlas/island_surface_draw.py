"""Paired clean endpoints and timed diffusion draws on analytic surfaces."""
import argparse
from itertools import product

import numpy as np
import torch

import island_surface as surface
from chord_draw import calibrated,sample_rows,timed_weights
from origin_fit import digest
from report import rows,table
from verify import encode

ARMS = ('difference',*surface.ARMS)
GRIDS = (('mesh',192),('scan',256))


def points(name,sample_set,n):
    import topology
    # geometry(grid=192) measures coverage on mesh vertices, but reports the
    # errors of score.scan(n=256), which uses strip midpoints on Möbius.
    if name=='mobius' and sample_set=='scan':
        i = np.arange(n*n)
        q = topology._surface(name,(i//n+.5)*2*np.pi/n,(i%n+.5)/n-.5)
    else:
        q = topology._mesh(name,n)[0]
    pr = topology.ManifoldDataset(name,high_dim=64,seed=1).projection_matrix
    return torch.from_numpy(q@pr.T)


@torch.no_grad()
def reconstruction(net,x):
    radius = (x-x.mean(0)).square().sum(1).mean().sqrt()
    errors = []
    for batch in x.split(1024):
        h = encode(net,batch)
        f,g = net.moe.expert_outputs(h)
        y = net.autoencoder.decode(f.flatten(0,1)).unflatten(0,g.shape)
        timed = timed_weights(net.moe.gate(h),batch.new_full((len(batch),1),.99))
        winner = g.argmax(1)
        if not torch.equal(winner,timed.argmax(1)):
            raise ValueError('Timed routing changed Top1')
        hard = y[torch.arange(len(batch)),winner]
        raw,weighted = [(y*w[:,:,None]).sum(1) for w in (g,timed)]
        errors.append(torch.stack([(p-batch).norm(dim=1) for p in (hard,raw,weighted)],1))
    hard,raw,weighted = (torch.cat(errors)/radius).T
    for policy,soft in [('raw',raw),('timed',weighted)]:
        row = dict(policy=policy)
        for key,e in [('soft',soft),('hard',hard)]:
            row[key] = float(e.square().mean().sqrt())
            row[key+'_max'] = float(e.max())
            row[key+'_ok'] = float((e<=.05).double().mean())
        yield row


def same_weights(a,b):
    x,y = a.state_dict(),b.state_dict()
    return x.keys()==y.keys() and all(torch.equal(v,y[k]) for k,v in x.items())


@torch.no_grad()
def run(tag,name,mode,seed,generate=False,device='cuda'):
    if generate and mode!='diffusion':
        raise ValueError('Generation requires diffusion checkpoints')
    folder = surface.location(tag,name,mode,seed)
    dest = folder/('samples.csv' if generate else 'reconstruction.csv')
    if dest.exists():
        raise FileExistsError(dest)
    training = rows(folder/'training.csv')
    split = int(training[0]['selected'])>0
    if (tuple(r['arm'] for r in training)!=(ARMS if split else ARMS[:1]) or
            any(len({r[k] for r in training})!=1 for k in ('observations','selected','steps'))):
        raise ValueError('Missing or unpaired surface arms')
    if generate:
        # Use exactly the high-dimensional training pool and native W1 reference
        # returned by the v7 data preparation, including its 5,000-point cut.
        ds,high,low,*_ = surface.prepare(name,1)
        ds.high,ds.low = high,low
        if digest(high)!=training[0]['observations']:
            raise ValueError('Training observations changed')
        ck = surface.read('originP1',name,mode,seed,1)
        start = surface.load(name,str((folder/'initial').relative_to(surface.OUT)),device)
    else:
        device = 'cpu'
        grids = [(kind,n,points(name,kind,n)) for kind,n in GRIDS]
    results,cache = [],{}
    for arm in ARMS:
        reuse = ''
        if split or arm=='difference':
            net = surface.model(folder,name,arm,device)
            if net.data_seed!=1:
                raise ValueError('Projection changed')
            if not generate:
                net.double()
            if arm=='axis':
                axis = net
            if arm=='quarter' and same_weights(net,axis):
                reuse = 'axis'
        else:
            reuse = 'difference'
        if reuse:
            batch = cache[reuse]
        elif generate:
            sampler = calibrated(ds,ck,start,net,1,seed,device,timed=True)
            batch = [dict(r,policy='timed') for r in
                     sample_rows(ds,sampler,1,seed,arm,device,timed=True)]
        else:
            batch = [dict(r,mode=mode,sample_set=kind,grid=n,n=len(x),observations=digest(x))
                     for kind,n,x in grids for r in reconstruction(net,x)]
        cache[arm] = batch
        results.extend(dict(r,name=name,data_seed=1,seed=seed,arm=arm,triggered=int(split),
                            reuse=reuse) for r in batch)
    table(dest,results)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('--dataset',nargs='+',choices=surface.SURFACES,default=surface.SURFACES)
    p.add_argument('--seed',nargs='+',type=int,default=(11,17,23))
    p.add_argument('--mode',nargs='+',choices=surface.MODES)
    p.add_argument('--generate',action='store_true')
    p.add_argument('--device',default='cuda')
    args = p.parse_args()
    torch.set_num_threads(1)
    modes = args.mode or (('diffusion',) if args.generate else surface.MODES)
    if args.generate and 'clean' in modes:
        p.error('Generation requires diffusion checkpoints')
    for name,mode,seed in product(args.dataset,modes,args.seed):
        run(args.tag,name,mode,seed,args.generate,args.device)
