"""Measure whether additional observations *within the original training window* help."""
import argparse
import copy
from pathlib import Path

import torch

from pilot import OUT,ROOT,save_state
from connected_fit import inputs
from coverage_probe import checkpoint,pde
from chord_check import bursts
from manifolds.lorenz import generate_training_data
from project_last import design
from readout_linear import fit_system,matrices,maps,noise_rows
from readout_fit import feasible
from report import table


def supplement(cfg,x):
    """The additional observations are de-duplicated before uniform sampling."""
    if cfg.name=='ks':
        meta = pde.load_data('ks')
        raw = bursts(pde.RAW,meta['split_ranges']['train'],meta['dt']).flatten(0,1)
        stats = checkpoint(cfg.source/'log/ks/x64_z64/seed1/normalization.pth')
        archive = (raw-stats['center'])/stats['scale']
        expected = 157
    else:
        archive = generate_training_data()['train'].flatten(0,1)
        expected = len(x)
    all_x = torch.cat([x.cpu(),archive.cpu()])
    values,ids = torch.unique(all_x,dim=0,return_inverse=True)
    used = torch.zeros(len(values),dtype=torch.bool)
    used[ids[:len(x)]] = True
    seen = int(used[ids[len(x):]].sum())
    if seen!=expected:
        raise ValueError(f'Unexpected training overlap {seen}, expected {expected}.')
    pool = values[~used]
    perm = torch.randperm(len(pool),generator=torch.Generator().manual_seed(1))
    return pool[perm[:len(x)]].to(x),len(archive),seen


def active_pairs(net,x,w):
    """For every training membership, keep the largest violated residual secant."""
    a,g = maps(net,x)
    mask = g.amax(1,keepdim=True)-g<.5
    owner,branch = torch.where(mask)
    err = a[owner,branch]@w-x[owner]
    p,r,ratio = [],[],[]
    for k in range(mask.shape[1]):
        members = torch.where(branch==k)[0]
        u,y = x[owner[members]],err[members]
        for chunk in members.split(256):
            # Work in double precision to retain nearly coincident samples.
            def dist(source,all_points):
                return torch.cdist(source,all_points,compute_mode='donot_use_mm_for_euclid_dist')
            length = dist(x[owner[chunk]],u)
            length[length<=1.e-12] = torch.inf
            peak,j = (dist(err[chunk],y)/length).max(1)
            p.append(chunk)
            r.append(members[j])
            ratio.append(peak)
    i,j,v = map(torch.cat,(p,r,ratio))
    use = v>.97
    i,j = i[use],j[use]
    dy = x[owner[i]]-x[owner[j]]
    norm = dy.norm(dim=1,keepdim=True)
    f = (a[owner[i],branch[i]]-a[owner[j],branch[j]])/norm
    return f,dy/norm,int((v>=1).sum()),float(v.max())


def soften(a,y,w,inv,radius):
    """Move only the excess part of the secant error towards 0.9."""
    if not len(a):
        return w
    err = a@w-y
    excess = err*(1.-.9/err.norm(dim=1,keepdim=True).clamp_min(.9))
    weight = (.05*radius)**2/len(a)
    lhs = torch.linalg.inv(inv)+weight*(a.T@a)
    return w-torch.linalg.solve(lhs,weight*(a.T@excess))


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    net,state,x,_,ts,_ = inputs(cfg)
    extra,n,seen = supplement(cfg,x)
    both = torch.cat((x,extra)).double()
    model = copy.deepcopy(net).double().eval().requires_grad_(False)
    x = x.double()
    radius = float((x-x.mean(0)).square().sum(1).mean().sqrt())
    block,_ = design(copy.deepcopy(model).cpu(),x.cpu(),ts,False)
    layer = model.autoencoder.decoder[-1]
    w = torch.cat((layer.weight.T,layer.bias[None]),0)
    # Keep noise probes, clean drift checks and hard constraints on the original pool.
    noise = noise_rows(model,x,ts,17)
    hold = noise_rows(model,x,ts,31).cpu().numpy()
    m = matrices(model,both,2)
    a,g = maps(model,x)
    point = a[g.amax(1,keepdim=True)-g<.5].cpu().numpy()
    trial,inv = fit_system(m,w,noise,radius,'full')
    rows = []
    for key in ('base','expanded','pairs'):
        if key=='base':
            u = w.cpu().numpy()
            stats = dict(fraction=0.,drift=0.,noisy=0.)
        else:
            if key=='pairs':
                trial = soften(f,y,torch.as_tensor(u,device=x.device),
                               torch.as_tensor(inv,device=x.device),radius).cpu().numpy()
            u,stats = feasible(block,inv,w.cpu().numpy(),trial,radius,point,hold)
            last = net.autoencoder.decoder[-1]
            last.weight.copy_(torch.from_numpy(u[:-1].T))
            last.bias.copy_(torch.from_numpy(u[-1]))
            (dest/key).mkdir()
            save_state(dest/key/f'{cfg.name}.pth',dict(state,model=net.state_dict(),
                       output_fit=dict(mode=key,start=cfg.start)))
        current = torch.as_tensor(u,device=x.device)
        f,y,bad,peak = active_pairs(model,both,current)
        feats,target = m['point']
        err = (feats@current-target).norm(dim=1)/radius
        row = dict(name=cfg.name,K=net.moe.n_experts,mode=key,original=len(x),archive=n,
                   duplicates=seen,extra=len(extra),second=int(m['keep'][:,1].sum()),
                   augmented_errors=int((err>.05).sum()),augmented_bad_sites=bad,
                   augmented_max=float(err.max()),augmented_rho=peak,**stats)
        print(row,flush=True)
        rows.append(row)
    table(dest/'pool.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=('ks','lorenz'))
    p.add_argument('tag')
    p.add_argument('start')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(p.parse_args())
