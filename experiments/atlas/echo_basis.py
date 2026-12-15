"""Transfer the neural 64-dimensional chart learner to standardized native fields."""
import argparse
from copy import deepcopy
from math import sqrt
from pathlib import Path
from types import SimpleNamespace

import torch

import learn
from ability_fit import train_gate,evidence
from echo_field import OUT,NAMES,DIM,fields,load,even,DRAWS,SAMPLES,sample,generation_distance,target_frames
from echo_gate import fit
from echo_time import calibrate,verify,dispatch,timed_weights,Scheduled,noise
from core.model import BottleneckNet
from holdout import neighborhood
from join_train import fit as align
from origin_fit import digest,fit as pretrain
from pilot import MoE_BottleneckNet,smooth,save_state
from report import table


def basis(train):
    """One fixed global linear input/output pair fitted without any test frames."""
    raw = train.cpu()
    dim = raw.shape[1]
    if dim<64:
        raise ValueError('Expected at least 64 observed dimensions')
    if dim==64:
        return torch.eye(64,dtype=raw.dtype)
    torch.manual_seed(1)
    # Standardization has already removed the mean of the training pool.
    v = torch.pca_lowrank(raw,q=64,center=False,niter=4)[2].contiguous()
    eye = torch.eye(64,dtype=v.dtype)
    if not torch.allclose(v.T@v,eye,atol=1.e-5,rtol=1.e-5):
        # Preserve the estimated span and sign convention for highly correlated fields.
        q,r = torch.linalg.qr(v.double(),mode='reduced')
        if r.diagonal().abs().min()<1.e-8:
            raise ValueError('Rank deficient training projection')
        v = (q*r.diagonal().sign()).to(raw).contiguous()
    torch.testing.assert_close(v.T@v,eye,atol=1.e-5,rtol=1.e-5)
    return v


def train(name,folder,ck,x,d,nn,factor,seed,device,reuse=False):
    path = folder/f'k{factor*d}'
    args = learn.arguments([str(path.relative_to(OUT)),name,'--endpoint-only','--device',device,
                            '--factor',str(factor),'--seed',str(seed),'--align','.5','--nn',str(nn)],
                           systems=(name,))
    args.pair_nn = 40
    if not reuse:
        learn.train(name,args,initial=ck['model'],observations=(x,None,d))
    start = MoE_BottleneckNet(64,intrinsic_dim=d,n_experts=factor*d)
    start.load_state_dict(load(path/f'{name}.pth')['model'])
    smooth(start.autoencoder,args.beta)
    smooth(start.moe,args.local_beta)
    start = start.to(device).eval().requires_grad_(False)
    net = deepcopy(start)
    obs = x.to(device)
    if reuse:
        archive = load(path/'atlas.pth')
        if archive['seed']!=seed:
            raise ValueError('Mismatched atlas')
        net.load_state_dict(archive['model'])
        _,s,err = evidence(start,obs)
        ok = err<=.05
        needs = ok.any(1)&((s>=s.amax(1,keepdim=True)-.5)&~ok).any(1)
        return start,net,dict(steps=3000 if needs.any() else 0)
    gate = train_gate(net,obs,seed,'set',.05)
    info = align(net,obs,seed,'difference')
    if (gate['new']!=info['gate'] or ck['meta']['observations']!=info['observations']
            or gate['observations']!=info['observations']):
        raise ValueError('Training data or frozen gate changed')
    save_state(path/'atlas.pth',dict(model=net.state_dict(),seed=seed))
    return start,net,gate


def switches(y,owner,sequence,factor):
    """Test each adjacent handoff on the two original observations."""
    diff = (y-sequence[:,None]).square().mean(-1).sqrt()*factor
    edges = torch.where(owner[1:]!=owner[:-1])[0]
    idx = torch.arange(len(sequence),device=y.device)
    best = diff.amin(1)
    row = dict(frames=len(sequence),active=owner.unique().numel(),
               failed=int((diff[idx,owner]>.05).sum()),unavailable=int((best>.05).sum()),
               oracle=float(best.square().mean().sqrt()),switches=len(edges))
    if len(edges):
        i,j = edges,edges+1
        u,v = owner[i],owner[j]
        gap = torch.stack([(y[a,u]-y[a,v]).square().mean(-1).sqrt()*factor for a in (i,j)]).amax(0)
        worst = torch.stack([diff[a,b] for a in (i,j) for b in (u,v)]).amax(0)
        row.update(both_ok=int((worst<=.05).sum()),gap95=float(gap.quantile(.95)),
                   gap_max=float(gap.max()),worst_error=float(worst.max()))
    return row


@torch.no_grad()
def score(name,mode,seed,raw,x,seq,factor,proj,net,w,gen):
    c = sqrt(64/seq.shape[1])
    base = net.autoencoder
    t = seq.new_full((len(seq),1),.99)
    h = base.encode(.99*(seq@proj*c),t)
    feat = torch.stack([expert(h)[0] for expert in net.moe.experts],1)
    y = base.decode(feat.flatten(0,1)).unflatten(0,feat.shape[:2])
    s = dispatch(net,h,t,y,w)*getattr(gen,'alpha',1.)
    full = (y@proj.T)/c
    owner = s.argmax(-1)
    row = switches(full,owner,seq,factor)
    truth = target_frames(name,seq)
    for label,hard in (('soft',False),('hard',True)):
        pred = (y[torch.arange(len(y)),owner] if hard else (timed_weights(s,t)[...,None]*y).sum(1))
        if gen is not None:
            # Different batch shapes can round the last bit of a time embedding.
            ref = gen(.99*(seq@proj*c),t,hard)[0]
            torch.testing.assert_close(ref,pred,rtol=1.e-4,atol=1.e-5)
        diff = even((pred@proj.T)/c-seq,1000)
        row[label+'_nrmse'] = float(diff.square().mean().sqrt())*factor
    row.update(n_test=min(1000,len(seq)),trajectory=digest(seq),retained=float(x.square().mean()),
               projected_floor=float(even(seq@proj@proj.T-seq,1000).square().mean().sqrt())*factor)
    draws = []
    if gen is None:
        return row,draws
    row.update(verify(deepcopy(gen).double().cpu(),x[:256].double()))
    for draw in DRAWS:
        noise = torch.randn((SAMPLES,raw),generator=torch.Generator().manual_seed(draw))
        # A standard Gaussian stays standard after orthogonal projection.
        z = noise.to(seq.device)@proj
        for label,hard in (('soft',False),('hard',True)):
            yhat,_ = sample(gen,z,gen.switch_time,hard)
            field = (yhat@proj.T)/c
            draws.append(dict(draw=draw,readout=label,n=SAMPLES,steps=100,n_truth=len(truth),
                              target=digest(truth),initial=digest(noise),noise64=digest(z),
                              w1=generation_distance(truth,field)*factor))
    return row,draws


def run(tag,name,seed,mode,archive,device,resume_first=False):
    parent = OUT/tag/f'{name}_{seed}_{mode}'
    d = DIM[name]
    if resume_first:
        if (mode!='diffusion' or not (parent/f'k{2*d}'/'adapter.pth').is_file()
                or (parent/f'k{4*d}').exists() or (parent/'scores.csv').exists()):
            raise ValueError('Expected only a complete first atlas and its adapter')
    elif parent.exists():
        raise FileExistsError(parent)
    raw,seq,factor,_,_ = fields(name,archive,device)
    dim = raw.shape[1]
    proj = basis(raw)
    x = (raw.cpu()@proj*sqrt(64/dim)).contiguous()
    del raw
    nn = neighborhood(x.numpy(),d)[0]
    proj = proj.to(device)
    print(name,dim,nn,float(x.square().mean()),flush=True)
    cfg = SimpleNamespace(tag=str(parent.relative_to(OUT)),mode=mode,seed=seed,data_seed=1,
                          device=device,batch=256,steps=100000)
    if not resume_first:
        pretrain(name,cfg,observations=x)
    ck = load(parent/mode/f's{seed}'/f'{name}.pth')
    meta0 = ck['meta']
    if (meta0['observations']!=digest(x) or meta0['name']!=name or meta0['seed']!=seed or
            meta0['mode']!=mode or meta0['steps']!=cfg.steps):
        raise ValueError('Mismatched training subset')
    scores,samples = [],[]
    for multiplier in (2,4):
        reuse = resume_first and multiplier==2
        start,net,gate = train(name,parent,ck,x,d,nn,multiplier,seed,device,reuse)
        w,_,_ = fit(net.cpu().double(),x.double())
        net.float().to(device)
        w = w.float().to(device)
        gen = None
        if reuse:
            early = smooth(BottleneckNet(64),18.)
            early.load_state_dict(ck['model'])
            saved = load(parent/f'k{2*d}'/'adapter.pth')
            late = noise.attach(deepcopy(net),saved['adapter'],device)
            late.switch_time = saved['clock']
            gen = Scheduled(early.to(device),late,w).requires_grad_(False).eval()
        elif mode=='diffusion':
            gen = calibrate(SimpleNamespace(high=x),start,net,ck,w,seed,device)
            save_state(parent/f'k{multiplier*d}'/'adapter.pth',
                       dict(adapter=gen.atlas.autoencoder.adapter.state_dict(),clock=gen.switch_time))
        meta = dict(name=name,phase=mode,seed=seed,d=d,k=d*multiplier,nn=nn,projection=digest(proj),
                    observations=digest(x),initial_model=ck['meta']['initial'],rng=ck['meta']['rng'],
                    steps=cfg.steps,gate_steps=gate['steps'],factor=factor,weight=digest(w),
                    clock=gen.switch_time if gen is not None else '',params=sum(p.numel() for p in net.parameters()))
        result,draws = score(name,mode,seed,dim,x,seq,factor,proj,net,w,gen)
        print(name,mode,meta['k'],result,flush=True)
        scores.append(dict(**meta,**result))
        samples.extend({**meta,'train_steps':cfg.steps,**r} for r in draws)
    table(parent/'scores.csv',scores)
    if samples:
        table(parent/'samples.csv',samples)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('name',choices=NAMES)
    p.add_argument('seed',type=int)
    p.add_argument('mode',choices=['clean','diffusion'])
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--resume-first',action='store_true',
                   help='Re-evaluate an existing first atlas, then train the second.')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
