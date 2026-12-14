"""Evaluate fitted MoE charts independently of the optimizer and local graph."""
import argparse
import math
from pathlib import Path

import torch
from torch import nn

from pilot import OUT,ROOT,SHAPES
from compact_test import paired
from coverage_probe import checkpoint
from normal_probe import measure
from pair_eval import groups,samples,summarize
from patch_audit import audit
from path_fit import pool
from report import table
from soft_tangent import audit_soft
from step_eval import explicit
from step_probe import probe
from tangent_direct import data,restore
from topology import _mesh
from transition_check import transition_check
import disk
import transition


def write(dest,key,rows):
    path = dest/(key+'.csv')
    if path.exists():
        raise FileExistsError(path)
    table(path,rows)


def normal(net,raw,test,factor,dest):
    train,ids = pool(raw.cpu(),'expand',dest)
    if ids is None or len(train)==len(raw):
        raise ValueError('No fitted extension for this comparison.')
    index = ids[ids>=len(raw)]
    if not ((ids[:len(index)]==index).all() or (ids[-len(index):]==index).all()):
        raise ValueError('Expected extension at one end.')
    row = measure(net,train[index].to(test),test,factor/math.sqrt(test.size(1)))
    print('normal',row['ratio_median'],row['zgap_steps_median'],flush=True)
    write(dest,'normal',[row])


def scores(net,data,factor,name,dest):
    rows = []
    for part in (['test','skipped','full'] if name=='lo' else ['test']):
        x = data[part].to(next(net.parameters()))
        timed = name in ('lo','cylinder','circle')
        r = summarize(net,x,factor,timed,name=='circle')
        if part=='test':
            r['noisy_check'] = explicit(net,x[:64],.8)
        if timed:
            track = torch.cat((x,x[:1])) if name=='circle' else x
            info = transition_check(net,track[None],factor)
            if r['switches']!=info['switch_count']:
                raise ValueError('Switch endpoints differ between diagnostics.')
            for k in ('transition_max','transition_c1_max','cycle_jac_max'):
                r[k] = info[k]
        print(part,'hard',r['hard'],'U_bad',r['U_bad'],'far',r['far'],
              'fail',r.get('fail'),'rev',r.get('U_reversals'),flush=True)
        rows.append(dict(split=part,**r))
    write(dest,'scores',rows)


class DeviceEncoder(nn.Module):
    """The mesh code runs on CPU. Transfer only the dense patch calculations."""
    def __init__(self,enc,device):
        super().__init__()
        self.enc = enc.to(device)
        self.device = device

    def forward(self,x,sigma):
        return self.enc(x.to(self.device),sigma.to(self.device)).to(x)


def mesh(net,name,dest,device):
    raw,basis = _mesh(name,16384 if name=='circle' else 128)[:2]
    from topology import ManifoldDataset
    p = torch.as_tensor(ManifoldDataset(name,high_dim=64,seed=1).projection_matrix,
                        dtype=torch.double,device=device)
    x = torch.as_tensor(raw,device=device)@p.T
    b = torch.linalg.qr(p@torch.as_tensor(basis,device=device),mode='reduced').Q
    stats = probe(net,x,b)
    stats['overlap_sites'] = stats.pop('overlap')
    print('tangent',stats['soft_bad'],stats['domain_bad'],stats['sigma_min'],flush=True)
    net.cpu()
    net.autoencoder.enc = DeviceEncoder(net.autoencoder.enc,device)
    cells = disk.evaluate(net,name,n=96)
    write(dest,'cells',cells)
    for kind in ('A','U'):
        stats[kind] = sum(c['pl_pass'] for c in cells if c['domain']==kind)
    seam = transition.evaluate(net,name,n=96)
    for key in ('edges','both_ok','overlap','gap_max','transition_c1_max','cycle_jac_max'):
        stats[key] = seam[key]
    print('charts',stats['A'],stats['U'],stats['both_ok'],stats['gap_max'],flush=True)
    write(dest,'mesh',[stats])


@torch.no_grad()
def run(cfg):
    source = OUT/cfg.tag
    state = checkpoint(source/'model.pth')
    cfg.name = state['name']
    dest = source/cfg.dest
    dest.mkdir(exist_ok=True)
    early,p = data(cfg)
    seq,factor = groups(cfg,p)
    test = seq['test'].to(p.a)
    net = restore(early,state).to(cfg.device)
    if 'normal' in cfg.check and cfg.name=='lo':
        normal(net,p.raw,test,factor,dest)
    if 'score' in cfg.check:
        scores(net,seq,factor,cfg.name,dest)
    if 'sample' in cfg.check:
        # Same initial noise as the previous ablation, before and after time calibration.
        before = restore(early,state,False).to(cfg.device)
        small = test[torch.linspace(0,len(test)-1,min(512,len(test)),device=test.device).long()]
        v0,v = paired(before,net,small,factor)
        r = samples(net,cfg,p,test,factor)
        r.update(v_before=v0,v_after=v)
        if cfg.before:
            r.update({'before_'+k:y for k,y in samples(before,cfg,p,test,factor).items()})
        print('samples',r,flush=True)
        write(dest,'sample',[r])
        del before
    if 'audit' in cfg.check and p.d==1:
        x = seq['full'] if cfg.name=='lo' else test
        x = x.to(device=cfg.device,dtype=torch.double)
        net.double()
        detail,_ = audit(net,x,factor,cfg.name=='circle')
        write(dest,'audit',detail)
        routing = audit_soft(net,x,factor,cfg.name=='circle')
        print('audit',[(r['bad'],r['rho']) for r in detail],routing['soft_bad'],flush=True)
        write(dest,'routing',[routing])
    if 'mesh' in cfg.check and cfg.name in SHAPES:
        mesh(net.double(),cfg.name,dest,cfg.device)


if __name__=='__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('tag')
    args.add_argument('--source',type=Path,default=ROOT)
    args.add_argument('--device',default='cuda')
    args.add_argument('--dest',default='check')
    args.add_argument('--before',action='store_true')
    options = ('score','sample','normal','audit','mesh')
    args.add_argument('--check',nargs='+',choices=options,default=options)
    torch.set_num_threads(1)
    run(args.parse_args())
