"""Official K4D2 training and matched reconstruction and generation on each projection."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import torch

from ability_sample import verify_soft
from chord_base import dataset
from cross_flow_eval import trajectory
from flow_test import heldout
from join_sample import verify_hard
from origin_fit import digest
from origin_report import DRAWS
from origin_switch import SplitDenoiser
from pilot import OUT,load,save_state
from report import table
from core import phase1,phase2
from core.model import BottleneckNet,MoE_BottleneckNet
from manifolds.evaluate import wasserstein_distance
from manifolds.run import leading_std,SAMPLES,SYSTEMS


def fit(x,ts,device):
    d,n1,n2 = SYSTEMS['lorenz']
    torch.manual_seed(1)
    global_net = BottleneckNet(64,64).to(device)
    phase1.train(x,global_net,n_epochs=n1,batch_size=256,lr=.001)
    torch.manual_seed(1)
    net = MoE_BottleneckNet(64,64,intrinsic_dim=d,n_experts=2*d).to(device)
    net.autoencoder.load_state_dict(global_net.state_dict())
    phase2.train(x,net,n_epochs=n2,batch_size=256,lr=.001,t_speciation=ts)
    torch.testing.assert_close(net.autoencoder.state_dict(),global_net.state_dict(),rtol=0,atol=0)
    return net.eval()


@torch.no_grad()
def reconstruct(net,ds,test_seed):
    x = ds.high
    radius = float((x-x.mean(0)).square().sum(1).mean().sqrt())
    tracks = heldout(ds,test_seed).double()
    summary,edges = trajectory(deepcopy(net).cpu().double(),tracks,radius)
    rec = {m:(sum(r[m]**2 for r in summary)/len(summary))**.5 for m in ('soft','hard')}
    return rec,dict(tracks=digest(tracks),observations=digest(x),
                    parameters=sum(p.numel() for p in net.parameters()),
                    switches=len(edges),fail=sum(r['both']>.05 for r in edges))


def replay(tag,source,data_seed,test_seed):
    dest = OUT/tag/f'd{data_seed}_reference.csv'
    if dest.exists():
        raise FileExistsError(dest)
    if data_seed==1:
        net = load('lorenz','base','cpu')
    else:
        ck = torch.load(OUT/source/f'd{data_seed}'/'v7.pth',map_location='cpu',weights_only=True)
        if ck['data_seed']!=data_seed or ck['seed']!=1:
            raise ValueError('Different reference data')
        net = MoE_BottleneckNet(64,64,intrinsic_dim=2,n_experts=4)
        net.load_state_dict(ck['model'])
    rows = []
    ds = dataset(data_seed)
    for test in (451174,test_seed):
        rec,meta = reconstruct(net.eval(),ds,test)
        rows.append(dict(data_seed=data_seed,seed=1,arm='v7',test_seed=test,**meta,**rec))
    dest.parent.mkdir(parents=True,exist_ok=True)
    table(dest,rows)


@torch.no_grad()
def evaluate(net,ds,data_seed,ts,test_seed):
    rec,meta = reconstruct(net,ds,test_seed)
    # Wrap the same model to test the production readout checks on both time branches.
    net.switch_time = ts
    wrapper = SplitDenoiser(net.autoencoder,net)
    obs = ds.high[:256].to(next(net.parameters()).device)
    common = dict(data_seed=data_seed,seed=1,arm='v7',test_seed=test_seed,**meta,
                  switch=ts,soft_delta=verify_soft(wrapper,obs),hard_delta=verify_hard(wrapper,obs))
    jobs = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for draw in DRAWS:
            z = torch.randn((SAMPLES,64),generator=torch.Generator().manual_seed(draw))
            for mode in ('soft','hard'):
                out = phase2.sample(net,ds,initial_noise=z,num_samples=SAMPLES,steps=100,
                                    t_speciation=ts,hard=mode=='hard')[0]
                if not torch.isfinite(out).all():
                    raise FloatingPointError(mode)
                job = pool.submit(wasserstein_distance,ds.low.numpy(),ds.project_down(out.cpu().numpy()))
                jobs.append((dict(**common,draw=draw,mode=mode,n=SAMPLES,steps=100,
                                  initial=digest(z),nrmse=rec[mode]),job))
        return [dict(**r,w1=j.result()) for r,j in jobs]


def run(tag,data_seed,test_seed,device):
    dest = OUT/tag/f'd{data_seed}'
    dest.mkdir(exist_ok=False,parents=True)
    ds = dataset(data_seed)
    ts = (1/(1+leading_std(ds.high))).item()
    if data_seed==1:
        net = load('lorenz','base',device).eval()
    else:
        net = fit(ds.high,ts,device)
        save_state(dest/'v7.pth',dict(model=net.state_dict(),data_seed=data_seed,seed=1))
    table(dest/'v7.csv',evaluate(net,ds,data_seed,ts,test_seed))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('--data-seed',type=int,required=True)
    p.add_argument('--test-seed',type=int,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--source',help='Read an existing v7 run to evaluate another set of trajectories.')
    torch.set_num_threads(1)
    args = p.parse_args()
    if args.source:
        replay(args.tag,args.source,args.data_seed,args.test_seed)
    else:
        run(args.tag,args.data_seed,args.test_seed,args.device)
