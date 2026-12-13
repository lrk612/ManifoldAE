"""Check expert-wise inference on the field and time-series checkpoints."""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch

from pilot import ROOT, OUT, smooth
from coverage_probe import checkpoint, fields
from core.phase2 import sampling_prediction
from field_noise import Corrected, FieldCorrection
from pde_transfer import SYSTEMS, even
from pde.evaluate import SAMPLES, sample, generation_distance
from real_check import GROUP, MoE_BottleneckNet, TemporalNet, load_data
from report import table


def field_models(name,cfg):
    tracks,scale,models = fields(name,cfg)
    seq = tracks.flatten(0,1)
    test = even(seq,1000)
    truth = even(seq if name=='fhn_stable' else test,SAMPLES)
    root = OUT/'pde_transfer'
    for label,tag in [('uniform','chart_cal'),('aligned','aligned_cal')]:
        state = checkpoint(root/label/f'{name}_refined.pth')
        if label=='uniform':
            yield 'v7',models['v7'],state['ts'],test,truth,scale,0
        yield label,models[label],state['ts'],test,truth,scale,0
        ck = checkpoint(root/tag/f'{name}_adapter.pth')
        if ck['source']!=label:
            raise ValueError('Wrong calibration checkpoint.')
        adapter = ck['adapter']
        corr = FieldCorrection(adapter['basis'],adapter['scale'])
        corr.load_state_dict(adapter)
        net = copy.deepcopy(models[label])
        net.autoencoder = Corrected(net,corr)
        yield tag,net,ck['ts'],test,truth,scale,0


def series_models(name,cfg):
    folder = OUT/'real_refine/keep'/name
    ds = load_data(name,cfg.device,root=cfg.source/'data/timeseries')
    n = len(ds.test)
    ranks = np.random.default_rng(20261213).choice(n,min(n,8192),replace=False)
    test = ds.from_ranks(ds.test,ranks)
    dtype = torch.float64 if n>2**24 else torch.float32
    indices = torch.linspace(0,n-1,SAMPLES,device=cfg.device,dtype=dtype).long()
    truth = ds.from_ranks(ds.test,indices.cpu().numpy())
    settings = checkpoint(folder/'refined.pth')['args']
    d,ts = settings['d'],settings['ts']
    root = cfg.source/'log/timeseries'/GROUP[name]/name/f'x{ds.width}_z64/seed1'
    for tag in ('v7','v7_more','refined','geo'):
        net = MoE_BottleneckNet(ds.width,intrinsic_dim=d,n_experts=2*d)
        if GROUP[name]=='cnn':
            net.autoencoder = TemporalNet(ds.C)
        if tag=='v7':
            net.load_state_dict(checkpoint(root/f'K{2*d}D{d}/MoE/model.pth'))
        else:
            path = OUT/'real_check/uniform'/name if tag=='geo' else folder
            ck = checkpoint(path/f'{tag}.pth')
            if ck['args']['d']!=d or abs(ck['args']['ts']-ts)>1e-6:
                raise ValueError('Incompatible series checkpoint')
            if tag=='geo':
                smooth(net.autoencoder,ck['args']['beta'])
                smooth(net.moe,ck['args']['local_beta'])
            net.load_state_dict(ck['model'])
        yield tag,net,ts,test,truth,1.,ds.C


@torch.no_grad()
def inspect(net,x,channels,scale):
    """Compare the public prediction to independently decoded branches."""
    values = []
    for block in x.split(96):
        t = block.new_full((len(block),1),.99)
        soft,gate = sampling_prediction(net,t*block,t,0.,hard=False)
        h = net.autoencoder.encode(t*block,t)
        p = net.moe.gate(h).softmax(1)
        y = torch.stack([net.autoencoder.decode(e(h)[0]) for e in net.moe.experts],1)
        mean = (p[...,None]*y).sum(1)
        torch.testing.assert_close(gate,p)
        torch.testing.assert_close(soft,mean,rtol=5e-5,atol=3e-5)
        hard = y[torch.arange(len(h),device=x.device),p.argmax(1)]
        err = (soft-block).square()
        expected = (p*(y-block[:,None]).square().mean(2)).sum(1)
        var = (p*(y-mean[:,None]).square().mean(2)).sum(1)
        torch.testing.assert_close(expected,(mean-block).square().mean(1)+var)
        values.append(torch.stack((err.mean(1),err[:,:channels].mean(1) if channels else err.mean(1),
                                   (hard-block).square().mean(1),expected,var,
                                   (mean-soft).abs().amax(1)),1))
    vals = torch.cat(values).double()
    soft,end,hard,expert,spread = vals[:,:5].mean(0).sqrt().cpu().numpy()*scale
    return dict(soft_rmse=soft,soft_end=end if channels else None,hard_rmse=hard,
                expert_rmse=expert,disagreement=spread,max_delta=float(vals[:,-1].max()))


@torch.no_grad()
def run(name,cfg):
    folder = OUT/'soft_transfer'
    folder.mkdir(exist_ok=True)
    dest = folder/f'{name}.csv'
    if dest.exists():
        raise FileExistsError(dest)
    records = []
    systems = field_models if name in SYSTEMS else series_models
    for tag,net,ts,x,truth,scale,channels in systems(name,cfg):
        net = net.to(cfg.device).eval()
        record = inspect(net,x,channels,scale)
        noise = torch.randn(truth.shape,generator=torch.Generator().manual_seed(20261129)).to(cfg.device)
        y,_ = sample(net,noise,ts,False)
        w1 = generation_distance(truth,y)*scale
        records.append(dict(name=name,tag=tag,K=net.moe.n_experts,n_test=len(x),ts=ts,
                            soft_w1=w1,**record))
        print(records[-1],flush=True)
    table(dest,records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('names',nargs='+',choices=[*SYSTEMS,*GROUP])
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    cfg = p.parse_args()
    torch.set_num_threads(2)
    for name in cfg.names:
        run(name,cfg)
