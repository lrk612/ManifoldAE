"""Localize the 25-step Cylinder alternation. Never mask network inputs or fit new gates."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import span_cylinder as cy


# The four disjoint parts partition the resized 200 x 100 field.
REGIONS = ('all','core','solid_edge','mixed','fluid')


def regions():
    x,y = torch.arange(40,420)[:,None],torch.arange(180)[None,:]
    solid = ((x-105)**2+(y-90)**2<20**2)[None,None]
    # Every population returns in two steps when all eight donors are solid.
    core = F.max_pool2d((~solid).float(),3,1,1)==0

    def touches(mask):
        return F.interpolate(mask.float(),size=(200,100),mode='bilinear',align_corners=False)[0,0]>0

    interior = ~touches(~core)
    pure = ~touches(~solid)
    fluid = ~touches(solid)
    parts = torch.stack([interior,pure&~interior,~pure&~fluid,fluid])
    if not (parts.sum(0)==1).all() or not parts.flatten(1).any(1).all():
        raise ValueError('Invalid Cylinder pixel partition')
    return torch.cat([torch.ones_like(parts[:1]),parts]).flatten(1)


def energy(diff,masks):
    """Sum both channel energies before aggregating frames. The first column is global."""
    u = diff.reshape(*diff.shape[:-1],2,masks.size(1)).double().square().sum(-2)
    return u@masks.double().T


def summarize(e,masks,kind,split,velocity=None):
    cells = masks.sum(1)
    rms = (e/(2*cells)).sqrt()
    share = e.sum(0)/e[:,0].sum() if e[:,0].sum()>0 else torch.zeros_like(e[0])
    for j,label in enumerate(REGIONS):
        row = dict(kind=kind,split=split,region=label,frames=len(e),pixels=int(cells[j]),
                   energy_share=float(share[j]),nrmse=float(rms[:,j].square().mean().sqrt()),
                   contribution=float((e[:,j].mean()/(2*cells[0])).sqrt()),
                   min_error=float(rms[:,j].min()),max_error=float(rms[:,j].max()),
                   above_05=int((rms[:,j]>.05).sum()))
        if velocity is not None:
            uv = velocity.double().mean(0).reshape(2,-1)[:,masks[j]].mean(1)
            row.update(ux=float(uv[0]),uy=float(uv[1]))
        yield row


def projection(x,p,factor,masks):
    return torch.cat([energy((v-v@p@p.T)*factor,masks) for v in x.split(64)])


def temporal(x,factor,masks):
    """The first saved step is 130000. One output interval toggles solver parity."""
    for step in (1,2):
        mid = x[step:-step]
        delta = (mid-(x[:-2*step]+x[2*step:])*.5)*factor
        diff = (x[2*step:]-x[:-2*step])*factor
        for name,v in [('midpoint',delta),('neighbor_gap',diff)]:
            e = energy(v,masks)
            for parity,split in enumerate(('even','odd')):
                start = (parity-step)%2
                for r in summarize(e[start::2],masks,name,split):
                    yield dict(r,half_spacing=25*step)


def model_audit(x,obs,full,factor,p,masks,ids):
    # Compare against the actual 8x table and replay only its frozen models.
    ref = cy.rows(cy.OUT/'spanCylinder/cylinder/summary.csv')
    ref = [r for r in ref if r['rate']=='8' and r['arm']=='frozen' and r['phase']=='diffusion']
    if len(ref)!=12:
        raise ValueError('Expected both gate settings for six frozen Cylinder models')
    c = (64/full.size(1))**.5
    for seed in (11,17,23):
        folder = cy.OUT/'echoBasis'/f'cylinder_{seed}_diffusion'
        for k in (2,4):
            group = [r for r in ref if int(r['seed'])==seed and int(r['k'])==k]
            net = cy.restore(folder,group[0],x.device)
            w = cy.risk_fit(net,x)
            logits,y = cy.predict(net,obs,w)
            e = torch.cat([energy(((z@p.T)/c-v[:,None])*factor,masks)
                           for z,v in zip(y.split(32),full.split(32))])
            chosen = logits.argmax(1)
            selected = e[torch.arange(len(e),device=e.device),chosen]
            meta = dict(seed=seed,k=k,weight=cy.digest(w))
            for parity,split in enumerate(('even','odd')):
                for row in summarize(selected[parity::2],masks,'owner',split):
                    yield dict(row,**meta)
            for gate in ('original','fitted'):
                control, = [r for r in group if r['gate']==gate]
                alpha = float(control['alpha'])
                s = logits*alpha
                if (not 0<alpha<=1 or not torch.equal(s.argmax(1),chosen)
                        or any(control[key]!=str(v) for key,v in {**ids,**meta}.items())):
                    raise ValueError('Mismatched dense trajectory, model or gate')
                for j in (0,REGIONS.index('fluid')):
                    err = (e[:,:,j]/(2*masks[j].sum())).sqrt()
                    stats = cy.support(s,err)
                    if j==0:
                        cy.check_coarse(dict(stats,owner=cy.digest(chosen),candidates=cy.digest(cy.band(s))),control)
                    yield dict(kind='support',split='test',region=REGIONS[j],gate=gate,alpha=alpha,
                               pixels=int(masks[j].sum()),**meta,**stats)


@torch.no_grad()
def run(tag,name,archive):
    dest = cy.OUT/tag/name/'summary.csv'
    if dest.exists():
        raise FileExistsError(dest)
    raw = np.load(archive/'data/raw/cylinder.npy',mmap_mode='r',allow_pickle=False)
    if raw.shape!=(500,2,200,100) or raw.dtype!=np.float32:
        raise ValueError('Invalid cylinder.npy')
    velocity = cy.simulate()
    audit = cy.pair(velocity,torch.from_numpy(raw[400:].copy()))
    train,seq,factor,_,root = cy.fields(name,archive,'cuda')
    stats = cy.load(root/'normalization.pth')
    center,scale = (stats[key].to('cuda') for key in ('center','scale'))
    full = (velocity.flatten(1).to('cuda')-center)/scale
    if not torch.equal(full[::8],seq):
        raise ValueError('Inconsistent native test frames')
    masks = regions().to('cuda')
    p = cy.basis(train)
    c = (64/train.size(1))**.5
    x = (train.cpu()@p*c).contiguous().to('cuda')
    p = p.to('cuda')
    ids = dict(trajectory=cy.digest(seq),observations=cy.digest(x),projection=cy.digest(p),**audit)
    results = list(summarize(projection(train,p,factor,masks),masks,'projection','train'))
    del train
    e = projection(full,p,factor,masks)
    velocity = velocity.to('cuda')
    for split,index in [('original',slice(None,None,8)),('test',slice(None)),
                        ('even',slice(None,None,2)),('odd',slice(1,None,2))]:
        results.extend(summarize(e[index],masks,'projection',split,velocity[index]))
    results.extend(temporal(full,factor,masks))
    for r in results:
        if r['kind']=='projection':
            print(r,flush=True)
    results.extend(model_audit(x,full@p*c,full,factor,p,masks,ids))
    dest.parent.mkdir(parents=True,exist_ok=True)
    cy.table(dest,[dict(r,name=name,factor=factor,**ids) for r in results])


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('tag')
    cli.add_argument('name',choices=['cylinder'])
    cli.add_argument('--archive',type=Path,required=True)
    torch.set_num_threads(1)
    run(**vars(cli.parse_args()))
