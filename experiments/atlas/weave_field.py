"""Read-only transfer of WEAVE to the archived K=2d neural field atlases."""
import argparse
from copy import deepcopy
from math import isclose,isfinite,sqrt
from pathlib import Path
from types import SimpleNamespace

import torch

import echo_basis as eb
from echo_probe import diagnose
from report import HERE,rows,table
from span_flow import inspect
from weave_draw import calibrate,dispatch,verify
from weave_fit import learn


def agree(record,actual,numeric=()):
    for k,value in actual.items():
        if k in numeric:
            same = isclose(float(record[k]),float(value),rel_tol=2.e-5,abs_tol=2.e-6)
        else:
            same = record.get(k,'')==str(value)
        if not same:
            raise ValueError(('Different field protocol',k,record.get(k),value))


def reference(folder,name,seed,mode,k):
    def selected(path):
        return [r for r in rows(path) if (r['name'],r['seed'],r['phase'],r['k'])==
                (name,str(seed),mode,str(k))]
    ref, = selected(folder/'scores.csv')
    paper, = selected(HERE/'results/echo_basis.csv')
    agree(paper,ref)
    draws = {}
    if mode=='diffusion':
        old = selected(folder/'samples.csv')
        archived = selected(HERE/'results/echo_basis_draws.csv')
        for v in old:
            index = int(v['draw']),v['readout']
            match, = [r for r in archived if (int(r['draw']),r['readout'])==index]
            agree(match,v)
            draws[index] = v
        if len(old)!=6 or set(draws)!={(i,m) for i in eb.DRAWS for m in ('soft','hard')}:
            raise ValueError('Incomplete metric draws')
    return ref,draws


def native(y,seq,proj,c,factor):
    # Lift in blocks. Never retain a trajectory-sized copy of every expert field.
    return torch.cat([((p@proj.T)/c-x[:,None]).square().mean(-1).sqrt()*factor
                      for p,x in zip(y.split(128),seq.split(128))])


def diagnostics(s,err,y,proj,c,factor):
    parents = torch.arange(s.size(1),device=s.device)
    row,win,_ = inspect(s[None],err[None],parents)
    owner = win[0]
    row = {k:v for k,v in row.items() if not k.startswith(('parent_','child_'))}
    row.update(frames=len(owner),active=owner.unique().numel(),failed=row['bad'],
               oracle=float(err.amin(1).square().mean().sqrt()),both_ok=row['switches']-row['fail'])
    i = torch.where(owner[1:]!=owner[:-1])[0]
    if len(i):
        u,v = owner[i],owner[i+1]
        worst = torch.stack([err[a,b] for a in (i,i+1) for b in (u,v)]).amax(0)
        def gap(a):
            return ((y[a,u]@proj.T)/c-(y[a,v]@proj.T)/c).square().mean(1).sqrt()*factor
        dist = torch.maximum(gap(i),gap(i+1))
        row.update(gap95=float(dist.quantile(.95)),gap_max=float(dist.max()),worst_error=float(worst.max()))
    return row,owner


@torch.no_grad()
def score(net,seq,proj,factor,w,theta,gen=None):
    c = sqrt(64/seq.size(1))
    z = seq@proj
    t = seq.new_full((len(seq),1),.99)
    xt = .99*(z*c)
    h = net.autoencoder.encode(xt,t)
    f = torch.stack([a(h)[0] for a in net.moe.experts],1)
    y = net.autoencoder.decode(f.flatten(0,1)).view_as(f)
    s = dispatch(net,h,t,y,w,theta)
    err = native(y,seq,proj,c,factor)
    if not torch.isfinite(s).all() or not torch.isfinite(err).all():
        raise FloatingPointError('Invalid test readout')
    row,owner = diagnostics(s,err,y,proj,c,factor)
    test = eb.even(seq,1000)
    row.update(n_test=len(test),projected_floor=float((eb.even(z,1000)@proj.T-test).square().mean().sqrt())*factor)
    for readout,hard in [('soft',False),('hard',True)]:
        g = torch.nn.functional.one_hot(owner,s.size(1)).to(s) if hard else eb.timed_weights(s,t)
        pred = (g[:,:,None]*y).sum(1)
        if gen is not None:
            actual,gate = gen(xt,t,hard)
            torch.testing.assert_close(actual,pred,rtol=1.e-4,atol=1.e-5)
            torch.testing.assert_close(gate,g[:,:,None],rtol=1.e-4,atol=1.e-5)
        diff = (eb.even(pred,1000)@proj.T)/c-test
        row[readout+'_nrmse'] = float(diff.square().mean().sqrt())*factor
    return row,owner


def generate(name,seq,proj,factor,gen,old):
    truth = eb.target_frames(name,seq)
    target = eb.digest(truth)
    c = sqrt(64/seq.size(1))
    for draw in eb.DRAWS:
        noise = torch.randn((eb.SAMPLES,seq.size(1)),generator=torch.Generator().manual_seed(draw))
        z = noise.to(seq.device)@proj
        info = dict(draw=draw,n=eb.SAMPLES,steps=100,n_truth=len(truth),
                    target=target,initial=eb.digest(noise),noise64=eb.digest(z))
        for label in ('soft','hard'):
            agree(old[draw,label],info)
            y,_ = eb.sample(gen,z,gen.switch_time,label=='hard')
            w1 = eb.generation_distance(truth,(y@proj.T)/c)*factor
            if not isfinite(w1) or w1<0:
                raise FloatingPointError('Invalid generated field distance')
            yield dict(**info,readout=label,w1=w1)


@torch.no_grad()
def run(tag,name,seed,mode,archive,device='cuda'):
    if tag!='weaveField':
        raise ValueError('Expected weaveField')
    folder = eb.OUT/'echoBasis'/f'{name}_{seed}_{mode}'
    dest = eb.OUT/tag/folder.name
    if dest.exists():
        raise FileExistsError(dest)
    d = eb.DIM[name]
    ref,old = reference(folder,name,seed,mode,2*d)
    raw,seq,factor,_,_ = eb.fields(name,archive,device)
    proj = eb.basis(raw)
    x = (raw.cpu()@proj*sqrt(64/raw.size(1))).contiguous()
    del raw
    if seq.is_cuda:
        torch.cuda.empty_cache()
    ck = eb.load(folder/mode/f's{seed}'/f'{name}.pth')
    info = ck['meta']
    if (info['name'],info['seed'],info['mode'],info['steps'],info['observations'])!=(
            name,seed,mode,100000,eb.digest(x)):
        raise ValueError('Mismatched Phase 1 checkpoint')
    nn = int(ref['nn'])
    start,net,gate = eb.train(name,folder,ck,x,d,nn,2,seed,device,reuse=True)
    train = x.double()
    w,scale,radius = eb.fit(net.cpu().double(),train)
    prior,_,err,_,risk = diagnose(net,train,w,scale,radius)
    params = learn(train,prior,risk,err)
    net.float().to(device)
    w,proj = w.float().to(device),proj.to(device)
    meta = dict(name=name,seed=seed,phase=mode,k=2*d,d=d,nn=nn,projection=eb.digest(proj),
                observations=eb.digest(x),initial_model=info['initial'],rng=info['rng'],steps=info['steps'],
                gate_steps=gate['steps'],factor=factor,weight=eb.digest(w),trajectory=eb.digest(seq),
                retained=float(x.square().mean()),params=sum(p.numel() for p in net.parameters()))
    agree(ref,meta,('factor','retained'))
    scores,samples = [],[]
    for policy in ('metric','wide'):
        theta = params[policy]
        controls = dict(policy=policy,theta=eb.digest(theta),beta=float(theta[0]),alpha=float(theta[1]),
                        multiplier=float(theta[2]),train_n=len(x))
        values = theta.to(w)
        gen = None
        if mode=='diffusion' and policy=='wide':
            gen = calibrate(SimpleNamespace(high=x),start,net,ck,w,values,seed,device)
            agree(ref,{'clock':gen.switch_time},('clock',))
        row,owner = score(net,seq,proj,factor,w,values,gen)
        if policy=='metric':
            base = owner
            keys = ('frames','active','failed','unavailable','switches','both_ok','n_test')
            floats = ('soft_nrmse','hard_nrmse','projected_floor','oracle','gap95','gap_max','worst_error')
            agree(ref,{k:row[k] for k in (*keys,*floats) if k in row and ref.get(k)},floats)
        row.update(changed=int((owner!=base).sum()),clock=ref['clock'])
        if mode=='diffusion':
            if policy=='metric':
                row.update({k:ref[k] for k in ('soft_delta','hard_delta')})
                samples.extend(dict(v,**controls) for v in old.values())
            else:
                row.update(verify(deepcopy(gen).cpu().double(),x[:256].double()),clock=gen.switch_time)
                for v in generate(name,seq,proj,factor,gen,old):
                    samples.append({**meta,**controls,'clock':gen.switch_time,'train_steps':info['steps'],**v})
        scores.append(dict(**meta,**controls,**row))
        print(name,seed,mode,policy,row,flush=True)
    dest.mkdir(parents=True,exist_ok=False)
    table(dest/'scores.csv',scores)
    if samples:
        table(dest/'samples.csv',samples)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('name',choices=eb.NAMES)
    p.add_argument('seed',type=int)
    p.add_argument('mode',choices=['clean','diffusion'])
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
