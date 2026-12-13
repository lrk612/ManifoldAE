"""Matched substitution controls and independent compact inference on native frames."""
import argparse
from pathlib import Path

import torch

from pilot import OUT,ROOT
from compact_model import compact
from coverage_probe import checkpoint
from patch_audit import audit
from patch_eval import tracks,evaluate,generate
from patch_model import Model
from patch_run import data
from report import table


def sizes(net):
    def count(mod):
        return sum(x.numel()*x.element_size() for x in mod.state_dict().values())
    base = net.autoencoder
    return dict(encoder_bytes=count(base.enc),decoder_bytes=count(base.dec),
                moe_bytes=count(net.moe),projection_bytes=sum(
                x.numel()*x.element_size() for x in (base.q,base.axes)))


def run(cfg):
    src = OUT/cfg.tag
    dest = OUT/cfg.dest
    dest.mkdir(exist_ok=False,parents=True)
    early,_,info,center,scale = data(cfg)
    seq,factor = tracks(cfg.name,info,center,scale)
    state = checkpoint(src/'compact.pth')
    if state['name']!=cfg.name:
        raise ValueError('Dataset mismatch.')
    # The candidate can run with Phase 1 and compact.pth alone.
    reference = None
    if cfg.mode!='main':
        teacher = checkpoint(OUT/state['src']/'denoise.pth')
        reference = Model.restore(early,teacher)
        if teacher['seed']!=state['seed'] or any(
                not torch.equal(v,state['moe'][k]) for k,v in reference.moe.state_dict().items()):
            raise ValueError('Expected identical frozen MoE parameters.')
    choices = [('poly','fourier')]
    if cfg.mode=='controls':
        choices = [('mlp_e','ref'),('ref','mlp_d'),('mlp_e','mlp_d'),
                   ('ref','fourier'),('poly','ref'),('mlp_e','fourier')]
    if cfg.mode=='routing':
        choices.append(('ref','ref'))
    part = 'full' if cfg.name=='lo' else 'test'
    rows,details = [],[]
    for enc,dec in choices:
        net = compact(early,state,enc,dec,reference).to(cfg.device)
        meta = dict(name=cfg.name,seed=state['seed'],encoder=enc,decoder=dec)
        if cfg.mode=='routing':
            from soft_tangent import audit_soft
            x = seq[part].to(device=cfg.device,dtype=torch.double)
            r = audit_soft(net.double(),x,factor,cfg.name=='circle')
            rows.append(dict(**meta,split=part,**sizes(net),**r))
            print(meta,r,flush=True)
            continue
        for key in (['test','skipped','full'] if cfg.name=='lo' else ['test']):
            x = seq[key].to(cfg.device)
            row = dict(**meta,split=key,**sizes(net),**evaluate(net,x,factor,cfg.name))
            if key=='test' and (cfg.mode=='main' or enc=='mlp_e' and dec=='mlp_d'):
                row.update(generate(net,cfg.name,x,factor,state['start']))
            print(enc,dec,key,*(f'{k}={row.get(k)}' for k in
                  ('hard','U_bad','switches','fail','U_reversals','transition_c1_max','soft_w1')),flush=True)
            rows.append(row)
            del x
        if cfg.mode=='main':
            x = seq[part].to(device=cfg.device,dtype=torch.double)
            records,trace = audit(net.double(),x,factor,cfg.name=='circle')
            details.extend(dict(**meta,split=part,**r) for r in records)
            print('audit',[(r['bad'],r['rho'],r['inverse_max']) for r in records],flush=True)
            table(dest/'audit.csv',details)
    table(dest/('routing.csv' if cfg.mode=='routing' else 'scores.csv'),rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=('lo','cylinder','circle'))
    p.add_argument('tag')
    p.add_argument('dest')
    p.add_argument('--mode',choices=('main','controls','routing'),default='main')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(p.parse_args())
