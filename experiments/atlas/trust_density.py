"""Refine time near fixed Lorenz roots using dense ODE output for evaluation only."""
import numpy as np
import torch

from arc_orbit import orbits
from arc_search import pack
from edge_eval import config,setup
from edge_roots import screen
from flow_witness import TIMES
from readout_eval import splits
from report import table
from spatial_fit import margins
from verify import encode


def paths(orbit,points,left,steps):
    runs,center,scale,proj = orbit
    track,frame = np.divmod(left.flatten().cpu().numpy(),len(TIMES))
    ticks = TIMES[frame,None]+np.linspace(0.,.01,steps+1)
    raw = np.empty((*ticks.shape,3))
    for i in np.unique(track):
        times = ticks[track==i]
        raw[track==i] = runs[i].sol(times.flatten()).T.reshape(*times.shape,3)
    x = (torch.from_numpy((raw-center)/scale).to(proj)@proj).view(*left.shape,steps+1,-1)
    # Match the original stored endpoints (rounded before observation projection).
    for pos in (0,1):
        torch.testing.assert_close(x[:,:,pos*steps],points[left+pos],atol=1.e-6,rtol=1.e-6)
        x[:,:,pos*steps] = points[left+pos]
    return x


def measure(x,r,inside,t,unit,parts):
    """Test the four corners of the subinterval pair containing the known root."""
    stride = (x.size(2)-1)//parts
    if stride*parts!=x.size(2)-1:
        raise ValueError('Non-nested grid.')
    left = (t*parts).long().clamp_max(parts-1)*stride
    idx = torch.stack([left,left+stride],-1)
    m = torch.arange(len(t),device=t.device)[:,None,None]
    side = torch.arange(2,device=t.device)[None,:,None]
    def at(v):
        return v[m,side,idx]
    def cross(v):
        return (v[:,0,:,None]-v[:,1,None,:]).norm(dim=-1)
    dx,dr,mask = cross(at(x)),cross(at(r)),at(inside)
    valid = mask[:,0,:,None]&mask[:,1,None,:]&(dx>1.e-12)
    full = valid.flatten(1).all(1)
    bad = (valid&(dr>=dx)).flatten(1).any(1)
    high = (at(r).norm(dim=-1)*unit>.05).flatten(1).any(1)
    return full,bad,full&~(bad|high)


def example(k,left,t,x,z,r,inside,p,unit):
    # Prefer transverse crossings away from endpoints, with comparable arc lengths.
    _,_,ok = measure(x,r,inside,t,unit,1)
    delta = z[:,:,-1]-z[:,:,0]
    a,b = delta.unbind(1)
    sine = (a[:,0]*b[:,1]-a[:,1]*b[:,0]).abs()
    quality = sine/delta.norm(dim=-1).amax(1).square().clamp_min(1.e-18)
    quality *= torch.minimum(t,1.-t).amin(1)
    quality *= ok&inside.flatten(1).all(1)
    best,i = quality.max(0)
    if best<=0.:
        return 0.,[]
    gap = float((p[i,0]-p[i,1]).norm()*unit)
    records = []
    for side in (0,1):
        track,frame = divmod(int(left[i,side]),len(TIMES))
        for step,w in enumerate(z[i,side]):
            records.append(dict(expert=k,side=side,track=track,frame=frame,
                                tick=step/(x.size(2)-1),root=float(t[i,side]),
                                z1=float(w[0]),z2=float(w[1]),dist=gap,
                                error=float(r[i,side,step].norm()*unit)))
    return float(best),records


@torch.no_grad()
def run(cfg):
    if cfg.train or cfg.sample or cfg.name!='lorenz' or cfg.tags!=['project']:
        raise ValueError('Use fixed held-out Lorenz orbits with the protected fit.')
    folder,bank,x,scale,_,ds = setup(cfg)
    unit = scale/x.size(1)**.5
    net = bank['project']
    log,trace = [],[]
    for split,v in splits(cfg,ds):
        packed = pack([v.double()])
        points,ids,_ = packed
        found = screen(net,packed,x.double(),unit,cfg,ds,split)
        orbit = orbits(ds,split,points,ids)
        best,chosen = 0.,[]
        for k,(pair,t,p,_) in enumerate(found):
            if not len(pair):
                continue
            left = ids[pair]
            obs = paths(orbit,points,left,64)
            h = torch.cat([encode(net,q) for q in obs.flatten(0,2).split(512)])
            inside = (margins(net,h)[:,k]>0).view(obs.shape[:-1])
            expert = net.moe.experts[k]
            code = expert.encoder(h)
            r = net.autoencoder.decode(expert.decoder(code)).view_as(obs)-obs
            z = code.view(*obs.shape[:-1],2)
            if not torch.isfinite(r).all() or not torch.isfinite(z).all():
                raise ValueError('Invalid dense replay.')
            for parts in (1,2,4,8,16,32,64):
                full,bad,clean = measure(obs,r,inside,t,unit,parts)
                log.append(dict(split=split,expert=k,parts=parts,roots=len(pair),full=int(full.sum()),
                                violated=int(bad.sum()),full_clean=int(clean.sum())))
            score,curve = example(k,left,t,obs,z,r,inside,p,unit)
            if score>best:
                chosen,best = curve,score
        trace.extend(dict(split=split,**r) for r in chosen)
        print(split,best,len(chosen),flush=True)
    table(folder/'density.csv',log)
    table(folder/'trace.csv',trace)


if __name__=='__main__':
    run(config())
