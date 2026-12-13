"""Evaluate unseen frames, chart order, switches and coupled diffusion samples."""
import argparse
import math
from pathlib import Path

import torch

from pilot import OUT,ROOT,prepare
from coverage_probe import checkpoint
from patch_model import Model
from patch_run import data
from report import table
from verify import encode
from pde_transfer import even
from pde.evaluate import sample,generation_distance
from manifolds.evaluate import wasserstein_distance
from topology import _mesh
from transition_check import transition_check
from order_audit import ordered
from seam_residual import residuals
from seam_probe import summary


def tracks(name,info,center,scale):
    if name=='circle':
        ds = prepare(name,1)[0]
        points = torch.from_numpy(_mesh(name,8192)[0]@ds.projection_matrix.T)
        return {'test':points.float()},8.
    factor = scale/info['evaluation_scale']
    if name=='lo':
        a = even(info['train'].flatten(0,1),2048)
        factor = scale/(a-a.mean(0)).square().mean().sqrt()
    seq = {part:(info[part].flatten(0,1)-center)/scale for part in ('train','val','test')}
    if name=='lo':
        # Frames skipped when taking the 4,096 training observations from the prefix.
        idx = torch.ones(len(seq['train']),dtype=torch.bool)
        idx[torch.arange(4096)*(len(idx)-1)//4095] = False
        seq['skipped'] = seq['train'][idx]
        seq['full'] = torch.cat([seq[p] for p in ('train','val','test')])
    return seq,float(factor)


@torch.no_grad()
def observations(net,x):
    features = torch.cat([encode(net,v) for v in x.split(128)])
    logits = net.moe.gate(features)
    values = [expert(features) for expert in net.moe.experts]
    z = torch.cat([pair[1] for pair in values],1)
    h = torch.stack([pair[0] for pair in values],1)
    y = torch.cat([net.autoencoder.decode(b) for b in h.flatten(0,1).split(128)])
    return logits,z,y.unflatten(0,logits.shape)


@torch.no_grad()
def evaluate(net,x,scale,name):
    g,z,y = observations(net,x)
    owner = g.argmax(1)
    err = (y-x[:,None]).square().mean(2).sqrt()*scale
    selected = err[torch.arange(len(x),device=x.device),owner]
    mix = (y*g.softmax(1)[...,None]).sum(1)
    soft = (mix-x).square().mean(1).sqrt()*scale
    # Compare the production Soft path to the explicit expert reduction.
    q = x[:64]
    pred = net(.99*q,q.new_full((len(q),1),.99))[0]
    hq = encode(net,q)
    fq,wq = net.moe.expert_outputs(hq)
    expected = (net.autoencoder.decode(fq.flatten(0,1)).unflatten(0,wq.shape)*wq[...,None]).sum(1)
    diff = float((expected-pred).abs().max())
    if not torch.allclose(expected,pred,rtol=1.e-5,atol=1.e-5):
        raise ArithmeticError('Soft inference does not match individual decodes.')
    def rms(v):
        return float(v.square().mean().sqrt())
    ids = torch.linspace(0,len(x)-1,min(1000,len(x)),device=x.device).long()
    support = g.amax(1,keepdim=True)-g<.5
    row = dict(n=len(x),soft=rms(soft),hard=rms(selected),soft_sub=rms(soft[ids]),
               hard_sub=rms(selected[ids]),hard_max=float(selected.max()),
               unsupported=int((err.amin(1)>.05).sum()),owner_bad=int((selected>.05).sum()),
               U_bad=int((err[support]>.05).sum()),U_max=float(err[support].max()),
               soft_check=diff,active=len(owner.unique()))
    closed = name=='circle'
    if closed:
        owner,x,y = [torch.cat((p,p[:1])) for p in (owner,x,y)]
    if name!='cylinder':
        distance = x.diff(dim=0).norm(dim=1)*(scale/math.sqrt(x.shape[1]))
        row.update(ordered(g,z,distance,closed))
    seam = summary(residuals(owner,x,y,scale))
    row.update(seam)
    audit = transition_check(net,x[None],scale,owner[None])
    if seam['switches']!=audit['switch_count']:
        raise ValueError('Switch count mismatch.')
    for key in ['transition_max','transition_c1_max','cycle_jac_max']:
        row[key] = audit[key]
    return row


@torch.no_grad()
def generate(net,name,x,scale,start):
    n = 5000 if name=='circle' else 192
    noise = torch.randn((n,x.shape[1]),generator=torch.Generator().manual_seed(20261129)).to(x)
    if name=='circle':
        ds,_,ref,*_ = prepare(name,1)
    else:
        truth = even(even(x,1000),n)
    row = {}
    for hard,key in [(False,'soft_w1'),(True,'hard_w1')]:
        y = torch.cat([sample(net,b,start,hard)[0] for b in noise.split(256)])
        if name=='circle':
            row[key] = wasserstein_distance(ref.numpy(),ds.project_down(y.cpu().numpy()))
        else:
            row[key] = generation_distance(truth,y)*scale
    return row


def run(cfg):
    folder = OUT/cfg.tag
    if (folder/'scores.csv').exists():
        raise FileExistsError(folder)
    early,_,info,center,scale = data(cfg)
    seq,factor = tracks(cfg.name,info,center,scale)
    rows = []
    for key in ('geometry','denoise'):
        state = checkpoint(folder/(key+'.pth'))
        if state['name']!=cfg.name:
            raise ValueError('Wrong dataset for evaluation.')
        net = Model.restore(early,state).to(cfg.device).eval()
        for part,t in seq.items():
            x = t.to(cfg.device)
            row = dict(name=cfg.name,tag=cfg.tag,variant=key,split=part,**evaluate(net,x,factor,cfg.name))
            if part=='test':
                row.update(generate(net,cfg.name,x,factor,state['start']))
            print(key,part,*(f'{k}={row.get(k)}' for k in
                  ('hard','hard_max','switches','fail','U_reversals','transition_c1_max','soft_w1')),flush=True)
            rows.append(row)
    table(folder/'scores.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=('lo','cylinder','circle'))
    p.add_argument('tag')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(p.parse_args())
