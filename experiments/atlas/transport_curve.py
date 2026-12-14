"""Test the same shared readout loss through a nonlinear endpoint on 1-D systems."""
import argparse
from pathlib import Path

import torch

from pilot import OUT,ROOT
from coverage_probe import checkpoint
from compact_test import paired
from pair_eval import groups,samples
from patch_audit import audit
from path_fit import pool
from report import table
from soft_tangent import audit_soft
from step_overlap import overlap
from tangent_direct import data,restore
from tangent_eval import scores
from transport_fit import family,clean
from verify import encode


def observations(net,p,state,dest):
    raw,ids = pool(p.raw.cpu(),'expand',dest)
    if ids is not None:
        raw = raw[ids]
    x = net.autoencoder.coordinates(raw.to(p.a))
    if len(x)!=state['n'] or x.mean(0).norm()>1.e-5:
        raise ValueError('Training observations differ from the frozen model.')
    h = encode(net,raw[:64].to(x))
    if not (h-clean(net,x[:64])).abs().max()<1.e-7:
        raise ValueError('Endpoint mismatch.')
    return x


@torch.no_grad()
def run(cfg):
    state = checkpoint(OUT/cfg.tag/'model.pth')
    if state['d']!=1 or state['K']!=2:
        raise ValueError('Expected scalar experts.')
    cfg.name = state['name']
    early,p = data(cfg)
    dest = OUT/cfg.dest
    dest.mkdir(exist_ok=False,parents=True)
    def model():
        return restore(early.float(),state).to(cfg.device)
    train = model().double()
    x = observations(train,p,state,dest)
    omega,variants,count = family(train,x,1,state['seed'],cfg.modes)
    print('training',len(x),'pairs',count,flush=True)
    del train
    seq,factor = groups(cfg,p)
    test = seq['test'].to(p.a)
    small = test[torch.linspace(0,len(test)-1,min(len(test),512),device=test.device).long()]
    for mode,w in variants.items():
        path = dest/mode
        path.mkdir()
        net = model()
        net.autoencoder.dec.omega,net.autoencoder.dec.readout = omega,w
        v0,v = paired(model(),net,small,factor)
        scores(net,seq,factor,cfg.name,path)
        sample = samples(net,cfg,p,test,factor)
        table(path/'sample.csv',[dict(name=cfg.name,seed=state['seed'],training=len(x),
              training_pairs=count,mode=mode,v_before=v0,v_after=v,**sample)])
        print(mode,'v',v,'W1',sample['soft_w1'],flush=True)
        # Geometry only. LO full has one switch, the held-out tail may have none.
        part = 'full' if cfg.name=='lo' else 'test'
        track = seq[part].to(device=cfg.device,dtype=torch.double)
        net.double()
        detail,trace = audit(net,track,factor,cfg.name=='circle')
        table(path/'domain.csv',detail)
        response = audit_soft(net,track,factor,cfg.name=='circle')
        use = (trace[:,:2].amax(1,keepdim=True)-trace[:,:2]<.5).all(1)
        if int(use.sum())!=response['overlap_n']:
            raise ValueError('Overlap count mismatch.')
        checks = overlap(net,track[use.to(track.device)]) if use.any() else dict(ordered_pairs=0)
        table(path/'mesh.csv',[dict(part=part,**response,**checks)])
        print('ordered pairs',checks['ordered_pairs'],'outside',checks.get('outside'),flush=True)
        del track,net


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('dest')
    p.add_argument('--modes',nargs='+',default=['plain0','guard0','guard1'])
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(p.parse_args())
