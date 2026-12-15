"""Lorenz transfer to ten held-out trajectories, without treating them as a smooth surface."""
import argparse
import csv

import numpy as np
from scipy.integrate import solve_ivp
import torch

from pilot import OUT, load, prepare
from pde_transfer import seams, encode
from core import phase2
from manifolds.evaluate import wasserstein_distance
from manifolds.run import EVAL_SEED, SAMPLES


def heldout(ds,seed=None):
    # Reproduce the training normalization. The first 16 trajectories are
    # checked against the original generator, then excluded from evaluation.
    train_seed = getattr(ds,'train_seed',20261207)
    rng = np.random.default_rng(train_seed)
    initial = rng.uniform([-16,-16,12],[16,16,40],size=(26,3))
    # Only replace evaluation starts. Normalization and projection stay fixed.
    if seed is not None:
        if seed==train_seed:
            raise ValueError('The training seed cannot supply independent test starts.')
        initial[16:] = np.random.default_rng(seed).uniform([-16,-16,12],[16,16,40],size=(10,3))
    times = 20.+.01*np.arange(2000)

    def rhs(t,s):
        x,y,z = s
        return 10*(y-x), x*(28-z)-y, x*y-(8/3)*z

    paths = np.stack([solve_ivp(rhs,(0.,times[-1]),v,t_eval=times,method='DOP853',
                                rtol=1e-10,atol=1e-12).y.T for v in initial])
    train = paths[:16]
    obs = (paths-train.mean((0,1)))/train.std((0,1))
    np.testing.assert_allclose(obs[:16],ds.trajectories,atol=1e-6)
    return torch.from_numpy(obs[16:].astype('float32'))@torch.from_numpy(ds.projection_matrix.T)


@torch.no_grad()
def run(tags,device,output='lorenz.csv'):
    ds,x,truth,ts,_ = prepare('lorenz',1)
    tracks = heldout(ds).to(device)
    # Normalize reconstruction and seam length by the training RMS radius.
    radius = (x-x.mean(0)).square().sum(1).mean().sqrt().item()
    scale = np.sqrt(x.shape[-1])/radius
    noise = torch.randn((SAMPLES,x.shape[1]),generator=torch.Generator().manual_seed(EVAL_SEED)).to(device)
    rows = []
    for tag in tags:
        net = load('lorenz',tag,device)
        result = dict(tag=tag,radius=radius)
        for key,hard in [('soft',False),('hard',True)]:
            errors = []
            for block in tracks.flatten(0,1).split(1024):
                h = encode(net.autoencoder,block)
                rec,_ = net.moe(h,hard=hard,decode=net.autoencoder.decode)
                errors.append((rec-block).square().sum(1))
            result[key] = torch.cat(errors).mean().sqrt().item()/radius
            samples,_,_ = phase2.sample(net,ds,num_samples=SAMPLES,steps=100,
                                         t_speciation=getattr(net,'switch_time',None) or ts,
                                         hard=hard,initial_noise=noise)
            result[key+'_w1'] = wasserstein_distance(truth.numpy(),ds.project_down(samples.cpu().numpy()))
        print(result,flush=True)
        for i,track in enumerate(tracks):
            rows.append(dict(result,trajectory=i,**seams(net,track,scale)))
    with (OUT/output).open('w',newline='') as file:
        writer = csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tags',nargs='+')
    p.add_argument('--device',default='cuda')
    p.add_argument('--output',default='lorenz.csv')
    args=p.parse_args()
    torch.set_num_threads(1)
    run(args.tags,args.device,args.output)
