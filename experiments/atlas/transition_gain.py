"""Distinguish inverse error along a target chart from amplification of its normals."""
import torch

from chart_boundary import locate,segments
import chart_selection
from connected_fit import inputs
from pilot import OUT
from report import table
import scale_data
from scale_eval import options,tests
from scale_fit import build
from spatial_fit import margins
from step_overlap import differential
from verify import encode


def split(B,T,E):
    """B and T are decoder frames. E is the target encoder derivative."""
    norm = torch.linalg.matrix_norm
    Q,s,V = torch.linalg.svd(T,full_matrices=False)
    scale = norm(B)
    if (s[:,-1]<=1.e-12).any() or (scale<=1.e-12).any():
        raise ArithmeticError('Unresolved frame.')
    A = B/scale[:,None,None]
    tangent = Q.mT@A
    perp = A-Q@tangent
    # TE = QJ. Avoid forming the ambient square matrix.
    J = (s[:,:,None]*V)@E
    local = J@Q
    inverse = local@tangent-tangent
    leakage = J@perp
    full = norm(A-Q@(J@A))
    plane = norm(perp)
    within = norm(inverse+leakage)
    error = (full.square()-plane.square()-within.square()).abs()
    if not torch.isfinite(error).all() or (error>1.e-10*(1.+full.square())).any():
        raise ArithmeticError('Inconsistent projection energy.')
    # Local reconstruction operator on the tangent plane and on its complement.
    eye = torch.eye(local.size(1),device=local.device,dtype=local.dtype)
    spectral = lambda v:torch.linalg.svdvals(v)[:,0]
    return dict(full=full,plane=plane,within=within,inverse=norm(inverse),
                leakage=norm(leakage),self_gain=spectral(local-eye),
                normal_gain=spectral(J-local@Q.mT),sigma_min=s[:,-1],sigma_max=s[:,0])


def push(net,k,x):
    """Reverse differentiation takes d row gradients, independent of D."""
    e = net.moe.experts[k]
    with torch.enable_grad():
        p = x.detach().requires_grad_(True)
        z = e.encoder(encode(net,p))
        E = torch.stack([torch.autograd.grad(u.sum(),p,retain_graph=True)[0]
                         for u in z.unbind(1)],1)
    y,T = differential(lambda w:net.autoencoder.decode(e.decoder(w)),z.detach())
    return y,T,E


def evaluate(net,x,src,dst,d,radius):
    # Compare the same source frame at the actual transition input and at the
    # original observation. The latter is only a counterfactual diagnostic.
    h = encode(net,x)
    y,B = torch.empty_like(x),x.new_empty((*x.shape,d))
    for k in src.unique().tolist():
        idx = src==k
        e = net.moe.experts[k]
        y[idx],B[idx] = differential(lambda w:net.autoencoder.decode(e.decoder(w)),e.encoder(h[idx]))
    v = torch.cat([y,x])
    target = dst.repeat(2)
    out = {}
    for k in target.unique().tolist():
        idx = target==k
        for ids in torch.where(idx)[0].split(1024):
            u = v[ids]
            q,T,E = push(net,k,u)
            stats = split(B[ids%len(x)],T,E)
            stats.update(residual=(u-q).norm(dim=1)/radius)
            for label,val in stats.items():
                if label not in out:
                    out[label] = x.new_empty(len(v))
                out[label][ids] = val
    out['margin'] = margins(net,encode(net,v)).gather(1,target[:,None])[:,0]
    both = {label:t[:len(x)] for label,t in out.items()}
    both.update({'direct_'+label:t[len(x):] for label,t in out.items()})
    return dict(**both,move=(x-y).norm(dim=1)/radius,
                src_margin=margins(net,h).gather(1,src[:,None])[:,0])


def groups(net,tracks):
    def score(v):
        return net.moe.gate(encode(net,v))
    s = torch.cat([score(u) for u in tracks.flatten(0,1).split(512)])
    owner = s.argmax(1).view(tracks.shape[:2])
    a,b = torch.where(owner[:,:-1]!=owner[:,1:])
    if not len(a):
        return None
    pair = torch.stack((owner[a,b],owner[a,b+1]),1)
    data = segments(tracks,a,b)
    p,_,ok,_ = locate(score,data,pair,'hermite')
    x = torch.cat((*data[:2],p[ok]))
    labels = torch.cat([pair,pair,pair[ok]])
    inside = (margins(net,encode(net,x)).gather(1,labels)>0).all(1)
    end = torch.arange(len(x),device=x.device)<2*len(pair)
    masks = dict(inside=end&inside,beyond=end&~inside,tie=~end)
    return (x.repeat_interleave(2,dim=0),labels.flatten(),labels.flip(1).flatten(),
            {k:v.repeat_interleave(2) for k,v in masks.items()})


def summary(stats,mask,src,dst):
    values = {k:u[mask] for k,u in stats.items()}
    n = int(mask.sum())
    if not n:
        return dict(n=0)
    if not torch.isfinite(torch.stack(list(values.values()))).all():
        raise ArithmeticError('Invalid diagnostic.')
    peak = values['full'].argmax()
    bad = values['full']>1.
    leaking = values['leakage']>values['inverse']
    lost = values['margin']<=0
    record = dict(n=n,outside=int(lost.sum()),bad=int(bad.sum()),
                  bad_leak=int((bad&leaking).sum()),bad_out=int((bad&lost).sum()),
                  direct_bad=int((values['direct_full']>1.).sum()),
                  peak_src=int(src[mask][peak]),peak_dst=int(dst[mask][peak]))
    for key,v in values.items():
        record[key+'_peak'] = float(v[peak])
        if key in ('full','plane','within','leakage','inverse','direct_full','direct_plane',
                   'self_gain','normal_gain','move','direct_normal_gain','direct_self_gain'):
            record[key+'_rms'] = float(v.square().mean().sqrt())
    return record


@torch.no_grad()
def main(cfg):
    net,_,x,_,_,ds = inputs(cfg)
    models = chart_selection.prepare(cfg,build(net,x,cfg.fit),x)
    for model in models.values():
        model.double()
    radius = (x.double()-x.double().mean(0)).norm()/len(x)**.5
    d = net.moe.experts[0].decoder[0].in_features
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    def batches():
        for i,track in enumerate(scale_data.training(cfg,x,tracks_only=True)):
            yield f'train{i}',track.to(x.device)
        for fresh,seeds in [(False,[20261218,20261225]),(True,[20270218,20270225,20270314,20270321])]:
            cfg.fresh,cfg.seeds = fresh,seeds
            yield from tests(cfg,ds)
    records = []
    for split_name,tracks in batches():
        parts = groups(models['base'],tracks.double())
        if parts is None:
            continue
        u,src,dst,masks = parts
        for tag,model in models.items():
            ans = evaluate(model,u,src,dst,d,radius)
            for part,mask in masks.items():
                record = summary(ans,mask,src,dst)
                records.append(dict(split=split_name,tag=tag,part=part,**record))
            print(split_name,tag,len(src),float(ans['full'].max()),flush=True)
    table(dest/'gain.csv',records)


if __name__=='__main__':
    main(options(spatial=True))
