"""Find likely within-chart intersections from recorded frames alone."""
import torch

from arc_search import candidates,distinct,pack
from crossing_probe import det,solve
from edge_eval import config,setup
from edge_roots import screen
from jet_match import compare,target
from jet_paths import evaluate,hermite,stencil
from readout_eval import splits
from report import table
from spatial_fit import margins
from verify import encode


def positions(coeff,pair,t):
    if (pair.shape!=(len(pair),2) or t.shape!=pair.shape or pair.dtype!=torch.long
            or not ((pair>=0)&(pair<len(coeff))&(t>=0)&(t<=1)).all()):
        raise ValueError('Invalid edge or time.')
    p,_ = evaluate(coeff[pair.flatten()],t.reshape(-1,1))
    return p


def search(net,packed,coeff,parts,unit):
    """Intersect code polygons and optionally reject same-state or out-of-chart hits."""
    pts,ids,_ = packed
    ticks = torch.linspace(0,1,parts+1,device=pts.device,dtype=pts.dtype)
    obs = evaluate(coeff,ticks[None,:,None])[0]
    h = torch.cat([encode(net,q) for q in obs.flatten(0,1).split(1024)])
    # Use a buffer only in the coarse screen. Membership is tested at candidate times.
    domain = (margins(net,h)>-.5).view(len(ids),parts+1,-1).any(1)
    for k,expert in enumerate(net.moe.experts):
        use = torch.where(domain[:,k])[0]
        pair = ids.new_empty((0,2))
        t = pts.new_empty((0,2))
        if len(use)>1:
            v = h.view(len(ids),parts+1,-1)[use].flatten(0,1)
            z = torch.cat([expert.encoder(a) for a in v.split(2048)]).view(len(use),parts+1,2)
            idx,t = candidates(ids[use],z)
            pair = use[idx]
        keep = []
        for ij,s in zip(pair.split(4096),t.split(4096)):
            if not len(ij):
                continue
            p = positions(coeff,ij,s)
            ok = (margins(net,encode(net,p))[:,k]>0).view(-1,2).all(1)
            ok &= ((s>1.e-6)&(s<1.-1.e-6)).all(1)
            ok &= (p[::2]-p[1::2]).norm(dim=1)*unit>1.e-5
            keep.append(ok)
        if keep:
            mask = torch.cat(keep)
            pair,t = pair[mask],t[mask]
            unique = distinct(pair,t)
            pair,t = pair[unique],t[unique]
        yield k,pair,t


def refine(net,k,coeff,pair,t,unit):
    """Re-solve on the observation polynomial using only the observed frames."""
    encoder = net.moe.experts[k].encoder
    def code(x):
        return encoder(encode(net,x))
    found = []
    for ij,start in zip(pair.split(1024),t.split(1024)):
        if not len(ij):
            continue
        local = coeff[ij.flatten()]
        s = start
        for it in range(7):
            x,dx = evaluate(local,s.reshape(-1,1))
            z,dz = torch.func.jvp(code,(x,),(dx,))
            a,b = dz[::2],dz[1::2]
            gap = z[1::2]-z[::2]
            move,ok = solve(a,b,gap)
            if it<6:
                s = (s+torch.where(ok[:,None],move,0.)).clamp(0.,1.)
        sine = det(a,b).abs()/(a.norm(dim=1)*b.norm(dim=1)).clamp_min(1.e-30)
        ok &= (sine>1.e-4)&(gap.norm(dim=1)<1.e-10)
        ok &= ((s>1.e-6)&(s<1.-1.e-6)).all(1)
        ok &= (x[::2]-x[1::2]).norm(dim=1)*unit>1.e-5
        ok &= (margins(net,encode(net,x))[:,k]>0).view(-1,2).all(1)
        found.append((ij[ok],s[ok]))
    if not found:
        return pair,t
    a,b = map(torch.cat,zip(*found))
    keep = distinct(a,b)
    return a[keep],b[keep]


def blind(net,v,unit,polish=False):
    """Keep no reference path or hidden observations in the candidate builder."""
    packed = pack([v])
    points,ids,_ = packed
    for name in ('line','hermite','cubic','quintic'):
        coef = hermite(packed) if name=='hermite' else stencil(points,ids,dict(line=1,cubic=3,quintic=5)[name])
        sizes = (1,8) if name=='line' else (4,8,16)
        for parts in sizes:
            for k,pair,t in search(net,packed,coef,parts,unit):
                yield (name,parts,k),(pair,t)
                if polish and name=='quintic' and parts==16:
                    yield ('polished',parts,k),refine(net,k,coef,pair,t,unit)


@torch.no_grad()
def run(cfg):
    if cfg.train or cfg.sample or cfg.tags!=['project'] or cfg.parts!=16 or cfg.buffer!=.5:
        raise ValueError('Expected the held-out project control.')
    folder,bank,x,scale,_,ds = setup(cfg)
    net = bank['project']
    unit = scale/x.size(1)**.5
    log,errors = [],[]
    for split,v in splits(cfg,ds):
        if cfg.name=='ks' and split=='standard':
            continue
        path = v.double()
        # Compute both candidate sets before running the fine reference.
        outputs = {}
        for stride in (1,2):
            obs = path[:,::stride].contiguous()
            outputs[stride] = dict(blind(net,obs,unit,polish=True))
            print(split,stride,'proposals ready',flush=True)
        fine = screen(net,pack([path]),x.double(),unit,cfg,ds,split)
        for stride,trial in outputs.items():
            reference = [target(a,t,path.size(1),stride) for a,t,_,_ in fine]
            for (method,parts,k),result in trial.items():
                r = compare(reference[k],result)
                log.append(dict(split=split,stride=stride,method=method,parts=parts,expert=k,**r))
        obs = path[:,::2].contiguous()
        hidden = path[:,1:2*(obs.size(1)-1):2].flatten(0,1)
        packed = pack([obs])
        for name,d in [('line',1),('hermite',0),('cubic',3),('quintic',5)]:
            coeff = hermite(packed) if not d else stencil(*packed[:2],d)
            pred = evaluate(coeff,.5)[0]
            e = (pred-hidden).norm(dim=1)*unit
            errors.append(dict(split=split,method=name,n=len(e),rms=float(e.square().mean().sqrt()),
                               maximum=float(e.max()),p95=float(e.quantile(.95))))
        print(split,'reference',sum(len(a) for a,_,_,_ in fine),flush=True)
    table(folder/'detector.csv',log)
    table(folder/'hidden.csv',errors)


if __name__=='__main__':
    run(config())
