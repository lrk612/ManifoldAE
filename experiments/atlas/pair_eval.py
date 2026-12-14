"""Separate coordinate collisions from reconstruction on unordered and timed samples."""
import copy
import math

import torch

from pilot import OUT,SHAPES
from pair_model import arguments,restore
from pair_pool import pool
from patch_eval import tracks
from order_audit import ordered
from seam_residual import residuals
from seam_probe import summary
from ordered_length import certificates
from pde.evaluate import generation_distance,sample
from pde_transfer import even
from manifolds.evaluate import wasserstein_distance
from topology import _mesh
from verify import encode,probabilities
from report import table



def adjacency(x,scores,z,unit):
    """One distinct-index latent neighbor per owner, without matching expert labels."""
    owner = scores.argmax(1)
    edges,orders = [],[]
    for k in range(scores.size(1)):
        ids = torch.where(owner==k)[0]
        if not len(ids):
            continue
        code = z[ids,k]
        if code.shape[1]==1:
            orders.append(ids[code[:,0].argsort(stable=True)])
        if len(ids)<2:
            continue
        for a in ids.split(256):
            d = torch.cdist(z[a,k].double(),code.double(),compute_mode='donot_use_mm_for_euclid_dist')
            d.masked_fill_(a[:,None]==ids[None,:],torch.inf)
            b = ids[d.argmin(1)]
            edges.append((x[a].double()-x[b].double()).norm(dim=1)*unit)
    v = torch.cat(edges)
    row = dict(neighbors=len(v),far=int((v>.1).sum()),p95=float(v.quantile(.95)),worst=float(v.max()))
    if orders:
        items = list(certificates(x,orders,unit))
        row.update(length=items[0]['length'],required=max(r['bound'] for r in items))
    return row


def groups(cfg,p):
    if cfg.name in SHAPES:
        mesh = _mesh(cfg.name,8192 if p.d==1 else 96)[0]
        x = torch.from_numpy(mesh@p.info['ds'].projection_matrix.T).to(p.a)
        factor = 1./float((x-x.mean(0)).square().mean().sqrt())
        return dict(train=p.raw,test=x),factor
    stats = p.info['stats']
    seq,factor = tracks(cfg.name,p.info,stats['center'],stats['scale'])
    if cfg.name=='lo':
        return dict(train=p.raw,skipped=seq['skipped'],val=seq['val'],test=seq['test'],full=seq['full']),factor
    return dict(train=p.raw,test=seq['test']),factor


@torch.no_grad()
def summarize(model,x,factor,timed=False,closed=False):
    scores,codes,predictions = [],[],[]
    diff = 0.
    for u in x.split(64):
        a = encode(model,u)
        logits = model.moe.gate(a)
        f,z = (torch.stack(col,1) for col in zip(*(e(a) for e in model.moe.experts)))
        y = model.autoencoder.decode(f.flatten(0,1)).unflatten(0,logits.shape)
        if not scores:
            y0 = model(.99*u,u.new_full((len(u),1),.99))[0]
            p = probabilities(model.moe,logits)
            diff = float((y0-(y*p[:,:,None]).sum(1)).abs().max())
            if not diff<=5.e-5:
                raise ValueError(f'Explicit mixture error {diff}')
        scores.append(logits)
        codes.append(z)
        predictions.append(y)
    g,z,y = map(torch.cat,(scores,codes,predictions))
    info = adjacency(x,g,z,factor/math.sqrt(x.size(1)))
    owner = g.argmax(1)
    mix = (y*probabilities(model.moe,g)[:,:,None]).sum(1)
    soft = (mix-x).double().square().mean().sqrt()*factor
    err = (y-x[:,None]).square().mean(2).sqrt()*factor
    hard = err.gather(1,owner[:,None]).squeeze(1)
    use = g.amax(1,keepdim=True)-g<.5
    row = dict(n=len(x),active=int(owner.unique().numel()),hard=float(hard.square().mean().sqrt()),
               soft=float(soft),hard_max=float(hard.max()),owner_bad=int((hard>.05).sum()),
               U_bad=int((err[use]>.05).sum()),U_max=float(err[use].max()),soft_check=diff,**info)
    if timed:
        if closed:
            owner,x,y = [torch.cat((v,v[:1])) for v in (owner,x,y)]
        row.update(summary(residuals(owner,x,y,factor)))
        row.setdefault('fail',0)
        if z.size(2)==1:
            dx = x.diff(dim=0).norm(dim=1)*(factor/math.sqrt(x.size(1)))
            row.update(ordered(g,z[:,:,0],dx,closed))
    return row


def samples(model,cfg,p,x,factor):
    n = 5000 if cfg.name in SHAPES else 192
    noise = torch.randn(n,x.size(1),generator=torch.Generator().manual_seed(20261129)).to(x)
    row = {}
    for hard,key in [(False,'soft_w1'),(True,'hard_w1')]:
        y = sample(model,noise,.8,hard)[0]
        row[key+'_finite'] = int(torch.isfinite(y).all(1).sum())
        if row[key+'_finite']!=n:
            row[key] = None
        elif cfg.name in SHAPES:
            row[key] = wasserstein_distance(p.info['truth'].numpy(),p.info['ds'].project_down(y.cpu().numpy()))
        else:
            truth = even(even(x,1000),n)
            # A common positive rescaling leaves the optimal transport plan unchanged.
            c = max(1.,float(y.abs().max())/1.e4)
            row[key] = generation_distance(truth.double()/c,y.double()/c)*c*factor
    return row


@torch.no_grad()
def run(cfg,loader=restore,output='eval',p=None):
    folder = OUT/cfg.tag
    dest = folder/(output+'.csv')
    if dest.exists():
        raise FileExistsError(dest)
    if p is None:
        p = pool(cfg)
    data,factor = groups(cfg,p)
    rows = []
    for mode in cfg.modes:
        net = loader(p,cfg,mode,folder)
        for split,x in data.items():
            x = x.to(p.a)
            timed = cfg.name=='lo' or (split=='test' and cfg.name in ('circle','cylinder'))
            r = summarize(net,x,factor,timed,cfg.name=='circle')
            if split=='test':
                r.update(samples(net,cfg,p,x,factor))
                u = x[:64]
                t = torch.linspace(.8,.99,len(u),device=x.device)[:,None]
                gen = torch.Generator(device=x.device).manual_seed(31)
                noisy = t*u+(1.-t)*torch.randn(u.shape,device=x.device,generator=gen)
                h = net.autoencoder.encode(noisy,t)
                f,w = net.moe.expert_outputs(h)
                y = net.autoencoder.decode(f.flatten(0,1)).unflatten(0,w.shape)
                pred,_ = net(noisy,t)
                r['noisy_check'] = float((pred-(w[:,:,None]*y).sum(1)).abs().max())
                if not r['noisy_check']<=5.e-5:
                    raise ValueError('Noisy mixture differs from the explicit output.')
                if p.d==2 and cfg.name in SHAPES:
                    import transition
                    import disk
                    work = copy.deepcopy(net).cpu().double()
                    seam = transition.evaluate(work,cfg.name,n=96)
                    cells = disk.evaluate(work,cfg.name,n=96)
                    for kind in ('A','U'):
                        r[kind+'_disks'] = sum(c['pl_pass'] for c in cells if c['domain']==kind)
                    for key in ('edges','overlap','both_ok','gap_max','transition_c1_max'):
                        r[key] = seam[key]
            print(mode,split,'hard',r['hard'],'far',r['far'],'bound',r.get('required'),
                  'fail',r.get('fail'),'reversals',r.get('U_reversals'),flush=True)
            rows.append(dict(mode=mode,split=split,**r))
    table(dest,rows)


if __name__=='__main__':
    run(arguments())
