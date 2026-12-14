"""Fit coordinate changes using agreement of nearby velocities and a frozen inverse."""
import argparse
import math
import torch

from arc_gate import features
from arc_search import options,pack,tracks
from chart_regression import centers
from chart_step import decode_frame
from connected_fit import inputs
from edge_fit import interior
from latent_probe import normalize
from pilot import OUT
from receiver_fit import signature
from report import table
from scale_fit import build
from spatial_fit import margins
from verify import encode


TAGS = ('motion','faith','blend','ambient')
INNER = ('fence','inner','guided')


def neighbors(mid,ids,count=8):
    """Nearest midpoint pairs, excluding the same edge and any shared endpoint."""
    rows = []
    for start in range(0,len(ids),512):
        sl = slice(start,start+512)
        d = torch.cdist(mid[sl],mid,compute_mode='donot_use_mm_for_euclid_dist')
        d.masked_fill_((ids[sl,None]-ids).abs()<=1,torch.inf)
        val,j = d.topk(min(count,len(ids)),largest=False)
        a,b = torch.where(torch.isfinite(val))
        rows.append(torch.stack([start+a,j[a,b]],1))
    if not rows:
        return ids.new_empty((0,2))
    return torch.cat(rows)


def velocity_system(F,v,pairs):
    """Quadratic form for the mean squared difference of two vector increments."""
    gram = F.new_zeros(F.size(1),F.size(1))
    rhs = F.new_zeros(F.size(1),v.size(1))
    for rows in pairs.split(2048):
        i,j = rows.T
        diff = F[i]-F[j]
        gram += diff.T@diff
        rhs -= diff.T@(v[i]-v[j])
    return gram/max(1,len(pairs)),rhs/max(1,len(pairs))


def inverse_system(A,T,residual):
    """Normal equations for mean ||r_i + T_i C^T a_i||^2 in feature-major order."""
    n,p = A.shape
    d = T.size(-1)
    gram = T.transpose(1,2)@T
    rhs = (T.transpose(1,2)@residual[...,None]).squeeze(-1)
    blocks = [[A.T@(A*gram[:,i,j,None]) for j in range(d)] for i in range(d)]
    H = torch.stack([torch.stack(r,2) for r in blocks],1).reshape(p*d,p*d)
    return H/n,(-A.T@rhs)/n


def solve(H,data,smooth,d):
    G,B = smooth
    R,b = data
    eye = torch.eye(d,device=H.device,dtype=H.dtype)
    system = torch.kron((H+G).contiguous(),eye)+R
    return torch.linalg.solve(system,(B+b).reshape(-1)).reshape(-1,d)


def speed(v,pairs):
    if not len(pairs):
        return 0.
    a,b = pairs.T
    return float((v[a]-v[b]).norm()/math.sqrt(len(a)))


def fit_chart(net,k,x,ids,unit,frozen=None):
    """Use every original support frame, without obtaining any intersection labels."""
    expert = net.moe.experts[k]
    z = expert.encoder(encode(net,x))
    mean,W = normalize(x,z)
    W = W*unit
    inv = torch.linalg.inv(W)
    q = (z-mean)@W
    left = torch.where(ids[1:]-ids[:-1]==1)[0]
    right = left+1
    # Equal time spacings within a system. No chord crosses a track boundary.
    code_graph = neighbors(.5*(q[left]+q[right]),ids[left])
    obs_graph = neighbors(.5*(x[left]+x[right]),ids[left])
    c = centers(x,192)
    near = torch.cdist(c,x).kthvalue(min(24,len(x)),dim=1).values
    spacing = torch.cdist(c,c).kthvalue(min(2,len(c)),dim=1).values
    w = torch.maximum(near,spacing).clamp_min(1.e-6/unit)
    A = features(x,c,w)
    if frozen is not None:
        # The post-fit control reuses the motion coefficients in this exact basis.
        if not all(torch.equal(frozen[key].to(x),a) for key,a in [('c',c),('w',w)]):
            raise ValueError('Changed training basis.')
        A *= interior(net.moe.gate(encode(net,x)),k)
    M,v = A[right]-A[left],q[right]-q[left]
    H = .1*(A.T@A)/len(x)+.5*(M.T@M)/max(1,len(v))
    H.diagonal().add_(1.e-5)
    code = velocity_system(M,v,code_graph)
    obs = velocity_system(M,v,obs_graph)
    y,J = decode_frame(expert.decoder,expert.encoder.shared,z)
    torch.testing.assert_close(y,net.autoencoder.decode(expert.decoder(z)))
    data = inverse_system(A,(J@inv.T)*unit,(y-x)*unit)
    old = (y-x).norm(dim=1)*unit
    for tag in (INNER if frozen is not None else TAGS):
        fidelity = (0.,0.) if tag in ('motion','inner') else data
        smooth = {'faith':(0.,0.),'ambient':obs}.get(tag,code)
        if tag=='fence':
            coef = frozen['coef'].to(x)@W
        else:
            coef = solve(H,fidelity,smooth,z.size(1))
        dz = A@coef
        pred = net.autoencoder.decode(expert.decoder(z+dz@inv))
        err = (pred-x).norm(dim=1)*unit
        new = v+dz[right]-dz[left]
        if not torch.isfinite(pred).all():
            raise ValueError('Invalid nonlinear prediction.')
        r = dict(tag=tag,expert=k,frames=len(x),edges=len(left),pairs=len(code_graph),
                 kernels=len(c),before=int((old>.05).sum()),after=int((err>.05).sum()),
                 lost=int(((old<=.05)&(err>.05)).sum()),
                 rms=float(old.norm()/math.sqrt(len(x))),updated=float(err.norm()/math.sqrt(len(x))),
                 drift=float((pred-y).norm()*unit/math.sqrt(len(x))),
                 speed=float(v.norm()/math.sqrt(max(1,len(v)))),
                 moved_speed=float(new.norm()/math.sqrt(max(1,len(v)))),
                 variation=speed(v,code_graph),moved_variation=speed(new,code_graph),
                 ambient=speed(v,obs_graph),moved_ambient=speed(new,obs_graph))
        state = frozen if tag=='fence' else dict(c=c.cpu(),w=w.cpu(),coef=(coef@inv).cpu())
        yield tag,state,r


@torch.no_grad()
def train(cfg):
    if not cfg.train:
        raise ValueError('Expected training trajectories.')
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=False,parents=True)
    raw,_,x,scale,_,ds = inputs(cfg)
    base = build(raw,x,cfg.fit)['base'].double()
    (_,v), = tracks(cfg,x,ds)
    pts,edges,_ = pack([a.double() for a in v])
    # Add a gap between trajectories before chart restriction.
    consecutive = torch.zeros(len(pts),device=pts.device,dtype=torch.bool)
    consecutive[edges] = True
    ids = torch.arange(len(pts),device=pts.device)
    ids[1:] += (~consecutive[:-1]).long().cumsum(0)
    support = margins(base,encode(base,pts))>0
    original = {}
    if cfg.interior:
        saved = torch.load(OUT/cfg.interior/'separation.pth',map_location='cpu',weights_only=True)
        if saved['signature']!=signature(base,x):
            raise ValueError('Changed input model.')
        original = saved['layers']['motion']
        if set(original)!=set(range(support.size(1))):
            raise ValueError('Missing original chart.')
    layers,log = {t:{} for t in (INNER if original else TAGS)},[]
    for k,take in enumerate(support.T):
        for tag,state,r in fit_chart(base,k,pts[take],ids[take],scale/math.sqrt(x.size(1)),original.get(k)):
            layers[tag][k] = state
            log.append(r)
            print(k,tag,r['edges'],round(r['variation'],6),round(r['moved_variation'],6),
                  round(r['rms'],6),round(r['updated'],6),flush=True)
    torch.save(dict(layers=layers,signature=signature(base,x),interior=INNER if original else ()),
               folder/'separation.pth')
    table(folder/'flow.csv',log)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--interior',help='Frozen motion fit for the overlap-preserving controls.')
    train(options(p))
