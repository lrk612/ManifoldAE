"""Denoising calibration on fixed field charts. All fitted quantities use training data."""
import argparse
import csv
from pathlib import Path

import torch
from torch import nn

from pilot import OUT, ROOT, smooth, save_state
import data.pde as pde
from pde.run import SYSTEMS, SpatialMoEBottleneckNet
from core.model import MoE_BottleneckNet
from pde_transfer import evaluate, even, encode
from noise import Corrected, NoiseEncoder, fit


class FieldCorrection(nn.Module):
    """Use training PCs to keep the correction small on spatial grids."""
    def __init__(self, basis, scale):
        super().__init__()
        self.register_buffer('basis',basis)
        self.register_buffer('scale',scale)
        self.correction = NoiseEncoder(basis.shape[1])

    def forward(self,x,t):
        coords = (x@self.basis) / ((1.-t).square() + (t*self.scale).square()).sqrt()
        return self.correction(coords,t)


@torch.no_grad()
def chart_time(net,x,basis,d,initial):
    h = torch.cat([encode(net.autoencoder,v) for v in x.split(64)])
    ids = net.moe.gate(h).argmax(1)
    norms = []
    for i in ids.unique():
        data = x[ids==i]@basis
        if len(data)>d:
            norms.append(torch.linalg.svdvals(data-data.mean(0))[d-1]/(len(data)-1)**.5)
    return max(initial,1./(1.+float(torch.stack(norms).median())))


def run(name,cfg):
    pde.RAW = cfg.source/'data/raw'
    data = pde.load_data(name)
    x = data.pop('diffusion_train').to(cfg.device)
    center = x.mean(0)
    std = (x-center).square().mean().sqrt()
    x = (x-center)/std
    d = SYSTEMS[name][0]
    folder = OUT/'pde_transfer'/cfg.tag
    folder.mkdir(exist_ok=True,parents=True)
    dest = folder/f'{name}_adapter.pth'
    if dest.exists():
        raise FileExistsError(dest)
    state = torch.load(OUT/'pde_transfer'/cfg.charts/f'{name}_refined.pth',
                       map_location='cpu',weights_only=True)
    if state['name']!=name:
        raise ValueError(name)
    settings = state['args']
    k = settings.get('factor',2)*d
    if name=='ks':
        net = MoE_BottleneckNet(x.shape[1],64,intrinsic_dim=d,n_experts=k)
    else:
        net = SpatialMoEBottleneckNet(data['field_shape'],64,d,k)
    net.load_state_dict(state['model'])
    smooth(net.autoencoder,settings['beta'])
    smooth(net.moe,settings['local_beta'])
    net = net.eval().to(cfg.device).requires_grad_(False)
    torch.manual_seed(cfg.seed)
    _,s,v = torch.pca_lowrank(x,q=32,center=True,niter=4)
    ts = chart_time(net,x,v,d,state['ts'])
    print(name,'switch',state['ts'],ts,flush=True)
    adapter = FieldCorrection(v,s/len(x)**.5).to(cfg.device)
    fit(net,adapter,x,ts,cfg)
    with torch.no_grad():
        before = torch.cat([encode(net.autoencoder,u) for u in x.split(64)])
        net.autoencoder = Corrected(net,adapter).eval()
        after = torch.cat([encode(net.autoencoder,u) for u in x.split(64)])
        if not torch.equal(before,after):
            raise ValueError('Clean encoding changed')
    save_state(dest,dict(adapter=adapter.state_dict(),source=cfg.charts,ts=ts,
                         seed=cfg.seed,steps=cfg.steps,batch=cfg.batch,sample_target=cfg.sample_target))
    tracks = (data['test'].to(cfg.device)-center)/std
    ref = data['evaluation_scale']
    if name in ('lo','ks'):
        train = even(data['train'].flatten(0,1),2048).to(cfg.device)
        ref = (train-train.mean(0)).square().mean().sqrt()
    rows = evaluate(name,'calibrated',net,tracks,std.item()/ref.item(),ts,True)
    with (folder/f'{name}_scores.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('charts')
    p.add_argument('names',nargs='+',choices=SYSTEMS)
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--steps',type=int,default=5000)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--device',default='cuda')
    p.add_argument('--sample-target',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(1)
    for name in args.names:
        run(name,args)
