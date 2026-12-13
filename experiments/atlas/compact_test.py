"""Audit standalone fits, including a paired diffusion test with identical noise."""
import argparse
from pathlib import Path

import torch

from pilot import OUT,ROOT
from compact_direct import restore
from compact_eval import sizes
from coverage_probe import checkpoint
from patch_audit import audit
from patch_eval import tracks,evaluate,generate
from patch_run import data
from report import table
from soft_tangent import audit_soft


@torch.no_grad()
def paired(a,b,x,scale):
    """Use the full observation space, including components discarded by PCA."""
    gen = torch.Generator(device=x.device).manual_seed(20261214)
    result = []
    for q in x.split(64):
        t = q.new_full((len(q),1),.99)
        p = a.autoencoder.encode(q*t,t)
        if not torch.equal(p,b.autoencoder.encode(q*t,t)):
            raise ArithmeticError('Noise calibration modified clean features.')
        for _ in range(4):
            t = .8+.19*torch.rand((len(q),1),device=q.device,generator=gen)
            noisy = t*q+(1-t)*torch.randn(q.shape,device=q.device,generator=gen)
            loss = []
            for net in (a,b):
                base = net.autoencoder
                f,g = net.moe.expert_outputs(base.encode(noisy,t))
                pred = base.decode(f.flatten(0,1)).unflatten(0,g.shape)
                err = ((pred-q[:,None])*scale/(1-t[:,:,None])).square().mean(2)
                loss.append((g*err).sum(1))
            result.append(torch.stack(loss,1))
    return torch.cat(result).double().mean(0).tolist()


def run(cfg):
    dest = OUT/cfg.dest
    dest.mkdir(exist_ok=False,parents=True)
    early,_,info,center,scale = data(cfg)
    seq,factor = tracks(cfg.name,info,center,scale)
    state = checkpoint(OUT/cfg.tag/'compact.pth')
    if state['name']!=cfg.name:
        raise ValueError('Dataset mismatch.')
    net = restore(early,state).to(cfg.device)
    frozen = restore(early,state,False).to(cfg.device)
    meta = dict(name=cfg.name,seed=state['seed'],**sizes(net))
    test = seq['test'].to(cfg.device)
    v0,v = paired(frozen,net,test,factor)
    print('v',v0,v,flush=True)
    before = {'uncalibrated_'+k:y for k,y in generate(frozen,cfg.name,test,factor,.8).items()}
    gen = generate(net,cfg.name,test,factor,.8)
    print(before,gen,flush=True)
    del frozen,test
    rows = []
    for key in (['test','skipped','full'] if cfg.name=='lo' else ['test']):
        x = seq[key].to(cfg.device)
        r = evaluate(net,x,factor,cfg.name)
        print(key,r['hard'],r['U_bad'],r['switches'],r.get('fail'),flush=True)
        if key=='test':
            r.update(v_before=v0,v_after=v,**before,**gen)
        rows.append(dict(**meta,split=key,**r))
        del x
    table(dest/'scores.csv',rows)
    part = 'full' if cfg.name=='lo' else 'test'
    x = seq[part].to(device=cfg.device,dtype=torch.double)
    net.double()
    detail,_ = audit(net,x,factor,cfg.name=='circle')
    print('audit',[(r['bad'],r['rho'],r['inverse_max']) for r in detail],flush=True)
    table(dest/'audit.csv',[dict(name=cfg.name,seed=state['seed'],split=part,**r) for r in detail])
    routing = audit_soft(net,x,factor,cfg.name=='circle')
    table(dest/'routing.csv',[dict(**meta,split=part,**routing)])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=('circle','cylinder','lo'))
    p.add_argument('tag')
    p.add_argument('dest')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(p.parse_args())
