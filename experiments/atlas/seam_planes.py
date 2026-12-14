"""Separate the tangent-plane mismatch from the differential of the learned transition."""
import torch

from chart_boundary import locate,segments
import chart_selection
from connected_fit import inputs
from matched_projection import wrap
from pilot import OUT
from report import table
from scale_eval import options,tests
from scale_fit import build
from spatial_fit import margins
from step_overlap import differential
from verify import encode


def decompose(source,target,transition):
    """All matrices are evaluated at the actual source and transported codes."""
    norm = torch.linalg.matrix_norm
    denominator = norm(source)
    Q,s,_ = torch.linalg.svd(target,full_matrices=False)
    if (s[:,-1]<=1.e-12).any() or (denominator<=1.e-12).any():
        raise ArithmeticError('Unresolved decoder rank in transition.')
    best = Q@(Q.mT@source)
    actual = target@transition
    full = norm(source-actual)/denominator
    plane = norm(source-best)/denominator
    tangent = norm(best-actual)/denominator
    error = (full.square()-plane.square()-tangent.square()).abs()
    if not torch.isfinite(error).all() or (error>1.e-10*(1.+full.square())).any():
        raise ArithmeticError('Transition energy is not conserved.')
    return torch.stack([full,plane,tangent],1)


def evaluate(net,x,src,dst,d):
    """Group by source, then by target to avoid recomputing every ordered pair."""
    y,B = torch.empty_like(x),x.new_empty((*x.shape,d))
    h = encode(net,x)
    for k in src.unique().tolist():
        idx = src==k
        e = net.moe.experts[k]
        z = e.encoder(h[idx])
        y[idx],B[idx] = differential(lambda v:net.autoencoder.decode(e.decoder(v)),z)
    output = x.new_empty(len(x),3)
    for k in dst.unique().tolist():
        idx = dst==k
        e = net.moe.experts[k]
        p,b = y[idx],B[idx]
        # JVP of phi_j at y_i along the columns of D psi_i.
        def chart(u):
            return e.encoder(encode(net,p+(b@u[:,:,None]).squeeze(-1)))
        moved,C = differential(chart,p.new_zeros(len(p),d))
        _,T = differential(lambda w:net.autoencoder.decode(e.decoder(w)),moved)
        output[idx] = decompose(b,T,C)
    outside = margins(net,encode(net,y)).gather(1,dst[:,None])[:,0]<=0
    return output,outside


def summarize(values,lost):
    n = len(values)
    if not n:
        return dict(n=0,outside=0)
    peak = int(values[:,0].argmax())
    row = dict(n=n,outside=int(lost.sum()))
    for k,v in zip(('full','plane','tangent'),values.T):
        row[k+'_rms'] = float(v.square().mean().sqrt())
        row[k+'_peak'] = float(v[peak])
        row[k+'_p95'] = float(v.quantile(.95))
    return row


def audit(models,tracks,d):
    ref = models['base']
    def score(u):
        return ref.moe.gate(encode(ref,u))
    logits = torch.cat([score(u) for u in tracks.flatten(0,1).split(512)]).unflatten(0,tracks.shape[:2])
    owner = logits.argmax(2)
    a,b = torch.where(owner[:,:-1]!=owner[:,1:])
    ids = torch.stack([owner[a,b],owner[a,b+1]],1)
    data = segments(tracks,a,b)
    p,_,ok,_ = locate(score,data,ids,'hermite')
    x = torch.cat((*data[:2],p[ok]))
    labels = torch.cat([ids,ids,ids[ok]])
    shared = (margins(ref,encode(ref,x)).gather(1,labels)>0).all(1)
    end = torch.arange(len(x),device=x.device)<2*len(a)
    if not shared[~end].all():
        raise ArithmeticError('Visible tie outside its own overlap.')
    masks = dict(end=end,inside=end&shared,beyond=end&~shared,tie=~end)
    src = labels.flatten()
    dst = labels.flip(1).flatten()
    for tag,m in models.items():
        values,lost = evaluate(m,x.repeat_interleave(2,dim=0),src,dst,d)
        for part,mask in masks.items():
            idx = mask.repeat_interleave(2)
            yield dict(tag=tag,part=part,**summarize(values[idx],lost[idx]))


@torch.no_grad()
def main(cfg):
    net,_,x,_,_,ds = inputs(cfg)
    fitted,choice = chart_selection.restore(cfg,build(net,x,cfg.fit),x)
    models = {'base':fitted['base']}
    models.update({key:chart_selection.apply(fitted,tags) for key,tags in choice.items()})
    others = {tag:wrap(fitted[parent]) for tag,parent in
              [('second','base'),('matched','field'),('aligned','margin')]}
    for m in [*models.values(),*others.values()]:
        m.double()
    d = net.moe.experts[0].decoder[0].in_features
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    records = []
    for fresh,seeds in [(False,[20261218,20261225]),(True,[20270218,20270225,20270314,20270321])]:
        cfg.fresh,cfg.seeds = fresh,seeds
        for split,tracks in tests(cfg,ds):
            group = models if split in ('20270314','20270321') else {**models,**others}
            records.extend(dict(split=split,**r) for r in audit(group,tracks.double(),d))
            print(split,len(records),flush=True)
    table(dest/'planes.csv',records)


if __name__=='__main__':
    main(options(spatial=True))
