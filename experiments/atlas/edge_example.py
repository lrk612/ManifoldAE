"""One held-out example of a crossing matched on different time edges after refitting."""
import math

import torch

from arc_search import tracks,pack
from chart_boundary import interpolate
from edge_eval import config,setup
from edge_match import match
from edge_roots import screen
from edge_windows import windows
from latent_probe import normalize
from report import table
from spatial_fit import margins
from verify import encode


@torch.no_grad()
def run(cfg):
    if cfg.name!='ks' or cfg.train or cfg.tags!=['span'] or cfg.parts!=16:
        raise ValueError('Use a dense held-out KS screen for base and span.')
    folder,bank,x,scale,_,ds = setup(cfg)
    unit = scale/math.sqrt(x.size(1))
    packed = pack([a.double() for a in dict(tracks(cfg,x,ds))['bursts']])
    _,ids,data = packed
    base = bank['base']
    old,new = [screen(net,packed,x.double(),unit,cfg,ds,'bursts') for net in bank.values()]
    rows = []
    for k,(a,b) in enumerate(zip(old,new)):
        i,j,d = match(ids,a[:2],b[:2],2.)
        ok,_ = windows(ids,a[0][i],3)
        change = b[0][j]-a[0][i]
        ok &= (change.abs()==1).any(1)&(change.abs()<=1).all(1)
        rows.extend((float(d[g]),k,int(i[g]),int(j[g])) for g in torch.where(ok)[0])
    # Pick the most transverse baseline within the central half of observed time drifts.
    # Both curves must remain inside the same chart at every plotted location.
    rows.sort()
    out = []
    candidates = []
    for drift,k,i,j in rows[len(rows)//4:len(rows)-len(rows)//4]:
        origin,t = old[k][0][i],old[k][1][i]
        dest,u = new[k][0][j],new[k][1][j]
        delta = (ids[dest]-ids[origin])+u-t
        center = encode(base,x.double())
        use = margins(base,center)[:,k]>0
        enc = base.moe.experts[k].encoder
        mean,W = normalize(x.double()[use],enc(center[use]))
        # Each arc uses its own new root time. The two ranges are kept inside three edges.
        times = torch.stack([torch.cat([torch.linspace(max(-.99,min(-.1,float(v)-.14)),min(1.99,max(1.1,float(v)+.14)),
                           145,device=t.device,dtype=t.dtype),w[None],v[None]]).sort().values
                           for w,v in zip(t,delta+t)])
        offset = times.floor().long()
        if (offset.abs()>1).any():
            continue
        arcs = tuple(z[(origin[:,None]+offset).flatten()] for z in data)
        p,velocity = interpolate(arcs,(times-offset).reshape(-1,1),'hermite')
        h = encode(base,p)
        if not (margins(base,h)[:,k]>0).all():
            continue
        def q(net,obs):
            return ((net.moe.experts[k].encoder(encode(net,obs))-mean)@W)*unit
        coords = [q(net,p).view(2,-1,2) for net in bank.values()]
        def sample(z,at):
            return z[torch.arange(2,device=t.device),(times-at[:,None]).abs().argmin(1)]
        z0,z1 = sample(coords[0],t),sample(coords[1],delta+t)
        if max((z0[0]-z0[1]).norm(),(z1[0]-z1[1]).norm())>=1.e-8:
            raise ValueError('Illustrated crossings have not converged.')
        direction = sample(velocity.view(2,times.size(1),-1),t)
        p0 = sample(p.view(2,times.size(1),-1),t)
        diff = torch.func.jvp(lambda a:q(base,a),(p0,),(direction,))[1]
        sine = torch.linalg.det(diff).abs()/diff.norm(dim=1).prod()
        candidates.append((float(sine),k,ids[origin].tolist(),t.tolist(),(delta+t).tolist(),
                           times.tolist(),[r.tolist() for r in coords],drift))
    sine,k,edges,t,u,times,z,d = max(candidates,key=lambda r:r[0])
    for a,banks in enumerate(z):
        for side,curve in enumerate(banks):
            for at,(z1,z2) in zip(times[side],curve):
                out.append(dict(tag=('base','span')[a],expert=k,side=side,frame=edges[side],
                                time=at,first=t[side],last=u[side],z1=z1,z2=z2,
                                drift=d,sine=sine,changed=len(rows),eligible=len(candidates)))
    table(folder/'trace.csv',out)


if __name__=='__main__':
    run(config())
