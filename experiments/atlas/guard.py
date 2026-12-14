"""Fit the same fixed chart domains with or without worst-pair and transition losses."""
import argparse
import copy
from pathlib import Path

import torch
from torch.nn import functional as F

from pilot import OUT, ROOT, neighbors, save_state
from connected_fit import inputs
from learn import experts
from optimization import optimize
from verify import encode
from chord import ChordBank
from normal_bundle import bundle_loss


def distances(x):
    # Very short secants are lost to cancellation in Gram-based distances.
    return torch.cdist(x,x,compute_mode='donot_use_mm_for_euclid_dist')


class Domains:
    """The encoder and gate stay fixed, so the set of constraints is static."""
    @torch.no_grad()
    def __init__(self,net,x,h,width=8):
        score = net.moe.gate(h)
        owner = score.argmax(1)
        mask = score.amax(1,keepdim=True)-score < .5
        self.point,self.branch = torch.where(mask)
        self.near = torch.empty((len(self.point),width),device=x.device,dtype=torch.long)
        self.blocks = []
        for k in range(score.shape[1]):
            slot = torch.where(self.branch==k)[0]
            if not len(slot):
                continue
            ids = self.point[slot]
            dist = distances(x[ids])
            dist.fill_diagonal_(float('inf'))
            order = dist.topk(min(width,len(ids)),largest=False).indices
            self.near[slot] = ids[order[:,torch.arange(width,device=x.device)%order.shape[1]]]
            self.blocks.append((k,ids,dist))
        # Include both ends and both directions at a boundary found in training data.
        near = neighbors(x,width)
        a,b = torch.where(owner[:,None]!=owner[near])
        j = near[a,b]
        if not len(a):
            raise ValueError('No training edge switches charts.')
        self.seam = torch.stack([torch.cat([a,j]),torch.cat([owner[a],owner[j]]),
                                 torch.cat([owner[j],owner[a]])],1)

    @torch.no_grad()
    def worst(self,net,x,h,count):
        """Refresh two separate banks so rare point errors cannot hide short folds."""
        records = []
        for k,ids,dist in self.blocks:
            y = net.autoencoder.decode(net.moe.experts[k](h[ids])[0])
            r = y-x[ids]
            ratio = distances(r)/dist.clamp_min(1.e-12)
            rho,col = ratio.max(1)
            records.append((r.norm(dim=1),rho,ids,ids[col],torch.full_like(ids,k)))
        err,rho,i,j,k = [torch.cat(values) for values in zip(*records)]
        p = err.topk(min(count,len(i))).indices
        q = rho.topk(len(p)).indices
        return torch.stack((i[p],k[p],i[q],j[q],k[q]),1)


def local_decode(moe,z,k):
    """Decode selected low-dimensional coordinates, with gradients to each branch."""
    for index in (0,2):
        layer = [m.decoder[index] for m in moe.experts]
        w = torch.stack([m.weight for m in layer])[k]
        b = torch.stack([m.bias for m in layer])[k]
        z = torch.bmm(w,z[...,None]).squeeze(-1)+b
        if index==0:
            z = moe.experts[0].decoder[1](z)
    return z


def bridge(net,h,x,seam,direction,radius2):
    """Compare the overlap maps and finite differences of psi_j o phi_j o psi_i."""
    ids,k,l = seam.unbind(1)
    row = torch.arange(len(ids),device=x.device)
    base,moe = net.autoencoder,net.moe
    feat,code = experts(moe,h[ids])
    u = code[row,k]
    y,z = base.decode(torch.cat((feat[row,k],feat[row,l]))).chunk(2)
    endpoint = ((y-x[ids]).square()+(z-x[ids]).square()).sum(1).mean()/(2*radius2)
    # A symmetric probe of the source chart tests the target on off-sample values.
    coords = torch.cat([u+direction,u-direction])
    probe = base.decode(local_decode(moe,coords,k.repeat(2)))
    back = experts(moe,encode(net,probe))[0]
    pred = base.decode(back[torch.arange(len(probe),device=x.device),l.repeat(2)])
    upper,lower = (pred-probe).chunk(2)
    a,b = probe.chunk(2)
    den = (a-b).square().sum(1).detach().clamp_min(1.e-8*radius2)
    first = ((upper-lower).square().sum(1)/den).mean()
    return endpoint+.05**2*first


def differential(net,x,k,span,radius2=None,noise=None):
    """Compute the inverse and symmetry defects without forming an ambient Hessian."""
    base,moe = net.autoencoder,net.moe
    points = x.detach().requires_grad_(True)
    codes = experts(moe,encode(net,points))[1]
    z = codes[torch.arange(len(points),device=x.device),k]
    y = base.decode(local_decode(moe,z,k))
    dual = torch.zeros_like(y,requires_grad=True)

    def derivative(output,arg):
        return torch.autograd.grad(output.sum(),arg,create_graph=True)[0]

    pullback = derivative(y*dual,z)
    # B = D phi, T = D psi. Per-example independence lets us sum over the batch.
    b = torch.stack([derivative(v,points) for v in z.unbind(1)],1)
    t = torch.stack([derivative(v,dual) for v in pullback.unbind(1)],2)
    eye = torch.eye(z.shape[1],dtype=x.dtype,device=x.device)
    inverse = (b@t-eye).square().sum((1,2)).mean()/len(eye)
    # Only compare directions in the linear span of observed training variation.
    j = (span.T@t)@(b@span)
    symmetry = (j-j.transpose(1,2)).square().sum((1,2)).mean()/(2*len(eye))
    if radius2 is not None:
        return inverse,symmetry,bundle_loss(net,points,k,z,y,t,span,radius2,noise)
    return inverse,symmetry


def fit(net,x,ts,cfg,pairs=None):
    torch.manual_seed(cfg.seed)
    net.requires_grad_(False)
    teacher = copy.deepcopy(net)
    base,moe = net.autoencoder,net.moe
    h = encode(net,x)
    region = Domains(net,x,h)
    radius2 = (x-x.mean(0)).square().sum(1).mean()
    b = cfg.batch
    row = torch.arange(b,device=x.device)
    m = b//4
    d = moe.experts[0].encoder[-1].out_features
    use_chord = cfg.mode in ('foot','midpoint','foot_tube')
    use_bundle = cfg.mode in ('stationary','tube','foot_tube')
    use_diff = cfg.mode in ('inverse','normal') or use_chord or use_bundle
    if use_chord:
        extra = ChordBank(net,x,h,region,cfg.mode.split('_')[0],m)
    if use_diff:
        _,singular,vt = torch.linalg.svd(x-x.mean(0),full_matrices=False)
        span = vt[singular>1.e-5*singular[0]].T.contiguous()
        print('Training span',span.shape[1],flush=True)
    bank = region.worst(net,x,h,m)
    rates = [.00025,.00005]
    groups = [dict(params=module.requires_grad_(True).parameters(),lr=x.new_tensor(lr))
              for module,lr in zip((moe.experts,base.decoder),rates)]
    opt = torch.optim.Adam(groups,fused=True,capturable=x.is_cuda)

    def refresh(frac):
        if cfg.mode!='mean' and round(frac*cfg.steps)%100==0:
            bank.copy_(region.worst(net,x,h,m))
            if use_chord:
                extra.active.copy_(extra.worst(net,x,h))

    def step():
        opt.zero_grad(set_to_none=True)
        ix = torch.randint(len(region.point),(b,),device=x.device)
        i,k = region.point[ix],region.branch[ix]
        j = region.near[ix,torch.randint(region.near.shape[1],(b,),device=x.device)]
        u = torch.randint(len(x),(b,),device=x.device)
        t = .01+.98*torch.rand((b,1),device=x.device)
        eps = torch.randn_like(x[u])
        noisy = base.encode(t*x[u]+(1.-t)*eps,t)
        p = moe.gate(noisy).softmax(1)
        selected = (p.cumsum(1)<torch.rand_like(t)).sum(1).clamp_max(p.shape[1]-1)
        old = experts(teacher.moe,noisy)[0][row,selected]
        target = teacher.autoencoder.decode(torch.where(t<ts,noisy,old))
        a,c,v = experts(moe,torch.cat((h[i],h[j],noisy)))[0].chunk(3)
        pred = torch.where(t<ts,noisy,v[row,selected])
        y,z,w = base.decode(torch.cat([a[row,k],c[row,k],pred])).chunk(3)
        r,s = y-x[i],z-x[j]
        den = (x[i]-x[j]).square().sum(1).clamp_min(1.e-12*radius2)
        ordinary = .5*(r.square()+s.square()).sum(1).mean()/radius2
        ordinary = ordinary+.05**2*((r-s).square().sum(1)/den).mean()
        ordinary = ordinary+.1*(w-target).square().sum(1).mean()/radius2
        penalty = overlap = x.new_zeros(())
        if cfg.mode!='mean':
            p0,k0,p1,p2,k1 = bank.unbind(1)
            pts = torch.cat([p0,p1,p2])
            which = torch.cat([k0,k1,k1])
            f = experts(moe,h[pts])[0]
            rec = base.decode(f[torch.arange(len(pts),device=x.device),which])
            e,a1,a2 = (rec-x[pts]).chunk(3)
            length = (x[p1]-x[p2]).square().sum(1).clamp_min(1.e-12*radius2)
            error = e.norm(dim=1)/radius2.sqrt()
            ratio2 = (a1-a2).square().sum(1)/length
            penalty = F.relu(error-.035).square().mean()
            penalty = penalty+.05**2*F.relu(ratio2-.90**2).square().mean()
        seam = region.seam[torch.randint(len(region.seam),(m,),device=x.device)]
        direction = .01*F.normalize(torch.randn((m,d),device=x.device),dim=1)
        if cfg.mode=='bridge' or use_diff:
            overlap = bridge(net,h,x,seam,direction,radius2)
        loss = ordinary+2*penalty+.25*overlap
        if pairs is not None:
            loss = loss+pairs(net)
        if use_chord:
            loss = loss+2*extra.loss(net,x,h)
        if use_diff:
            if use_bundle:
                perturb = None if cfg.mode=='stationary' else eps[:m]
                inverse,symmetry,prior = differential(net,x[i[:m]],k[:m],span,radius2,perturb)
                loss = loss+4*prior
            else:
                inverse,symmetry = differential(net,x[i[:m]],k[:m],span)
            defect = inverse if cfg.mode=='inverse' else inverse+symmetry
            loss = loss+.25*.05**2*defect
        loss.backward()
        opt.step()
        return torch.stack((ordinary,penalty,overlap)).detach()

    optimize(step,opt,rates,cfg.steps,'guard',anneal=refresh,every=1000,floor=.01)


def run(cfg):
    dest = OUT/cfg.tag/f'{cfg.name}.pth'
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    net,state,x,_,ts,_ = inputs(cfg)
    fit(net,x,ts,cfg)
    params = dict(mode=cfg.mode,start=cfg.start,batch=cfg.batch,steps=cfg.steps,seed=cfg.seed)
    save_state(dest,dict(state,model=net.state_dict(),guard=params))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=('ks','lorenz'))
    p.add_argument('tag')
    p.add_argument('start')
    p.add_argument('mode',choices=('mean','focus','bridge','inverse','normal','foot','midpoint',
                                   'stationary','tube','foot_tube'))
    p.add_argument('--steps',type=int,default=5000)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--device',default='cuda')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--seed',type=int,default=1)
    torch.set_num_threads(1)
    run(p.parse_args())
