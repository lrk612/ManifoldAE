"""Run the observed-state coordinate update with the fixed transfer protocols."""
import argparse
from pathlib import Path
import torch

from coverage_probe import checkpoint,pde
from observed_step import update
from pde_transfer import SpatialMoEBottleneckNet
from pilot import OUT,ROOT,smooth
import step_series
import step_field


def periodic(name,cfg):
    """Use the periodic wave and its own weights, including training normalization."""
    if name!='fhn_stable':
        raise ValueError('Expected periodic FHN.')
    shape = (2,128,128)
    values = pde._read(cfg.source/'data/raw/fhn_periodic.npy',(5632,*shape))
    train = values[:4096]
    state = checkpoint(cfg.source/'log/fhn_stable/x32768_z64/seed1/normalization.pth')
    center,scale = state['center'],state['scale']
    ref = train.var(dim=0,unbiased=False).mean().sqrt().clamp_min(1.e-8)
    if not (torch.allclose(train.mean(0),center,atol=1.e-6) and torch.allclose(ref,scale,atol=1.e-6)):
        raise ValueError('Mismatched periodic statistics.')
    ck = checkpoint(OUT/'pde_transfer/matched/fhn_stable_refined.pth')
    net = SpatialMoEBottleneckNet(shape,64,1,2)
    smooth(net.autoencoder,ck['args']['beta'])
    smooth(net.moe,ck['args']['local_beta'])
    net.load_state_dict(ck['model'])
    tracks = ((values[4608:]-center)/scale)[None].to(cfg.device)
    return (tracks,float(scale/ref),net.to(cfg.device).eval().requires_grad_(False),
            ((train-center)/scale).to(cfg.device),ck['ts'])


def make(net,x):
    d = net.moe.experts[0].decoder[0].in_features
    if len(x)<=32:
        raise ValueError('Need at least 33 training points.')
    # Same radius rule as for the small systems. Block high-dimensional field distances.
    dist = torch.cat([torch.cdist(v,x).topk(33,largest=False).values[:,-1] for v in x.split(512)])
    var = dist.square().median()/d
    return update(net,x,var)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('names',nargs='+',choices=(*step_series.GROUP,'lo','cylinder','fhn_stable'))
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    cfg = p.parse_args()
    torch.set_num_threads(1)
    for name in cfg.names:
        if name in step_series.GROUP:
            step_series.run(name,cfg,update=make)
        else:
            loader = periodic if name=='fhn_stable' else step_field.field_inputs
            step_field.run(name,cfg,load=loader,update=make)
