"""Compare decoder changes on the same visible switches, in both directions."""
import math

import torch

from arc_search import pack
from chart_boundary import branches,locate
from segment_contact import brackets,subdivisions
from segment_eval import member
from verify import encode


def ties(net,run,parts):
    """Match the original dense Hermite search, including its bracketing policy."""
    values,vel = subdivisions(pack([run.double()])[2],parts)
    def scores(x):
        return net.moe.gate(encode(net,x))
    labels = torch.cat([scores(u).argmax(1) for u in values.flatten(0,1).split(1024)])
    pair,sub,stats = brackets(values,vel,labels.reshape(values.shape[:2]))
    if not len(pair):
        raise ValueError('No switches in the selected trajectories.')
    p,v,ok,err = locate(scores,sub,pair,'hermite')
    if not ok.any():
        raise ValueError('No visible switches in the selected trajectories.')
    stats.update(valid=int(ok.sum()),eq_error=err,interrupted=int((~ok).sum()))
    return p[ok],v[ok],pair[ok],stats


def frozen(net,p,pair):
    """Check features, scores and both active codes at the reference ties."""
    h = encode(net,p)
    s = torch.cat([net.moe.gate(u) for u in h.split(512)])
    z = [net.moe.experts[k].encoder(h[(pair==k).any(1)]) for k in pair.unique().tolist()]
    return h,s,*z


def transfer(net,y,dy,pair):
    """Apply the other branch at y_i and push dy_i through that map without rescaling."""
    out,vel = torch.empty_like(y),torch.empty_like(dy)
    target = pair.flip(1)
    for k in pair.unique().tolist():
        r,c = torch.where(target==k)
        def rec(u):
            return net.autoencoder.decode(net.moe.experts[k](encode(net,u))[0])
        for a,b in zip(r.split(512),c.split(512)):
            out[a,b],vel[a,b] = torch.func.jvp(rec,(y[a,b],),(dy[a,b],))
    return out,vel


def summary(name,x):
    if not torch.isfinite(x).all():
        raise ArithmeticError('Nonfinite contact residual.')
    return {name+'_p95':float(x.quantile(.95)),name+'_max':float(x.max()),
            name+'_rms':float(x.square().mean().sqrt())}


@torch.no_grad()
def evaluate(bank,run,unit,parts=8):
    """Report per-switch gaps and per-direction successes and transition residuals."""
    if next(iter(bank),None)!='base' or not math.isfinite(unit) or unit<=0:
        raise ValueError('Expected a base-first model bank and positive observation scale.')
    p,v,pair,common = ties(bank['base'],run,parts)
    rows = []
    for tag,net in bank.items():
        state = frozen(net,p,pair)
        if tag=='base':
            reference = state
        elif any(not torch.equal(a,b) for a,b in zip(state,reference)):
            raise ValueError('Changed gate or encoder at reference switches.')
        y,dy = branches(net,p,pair,v)
        inside = member(net,y.flatten(0,1),pair.repeat_interleave(2,0)).view(-1,2)
        accurate = (y-p[:,None]).norm(dim=2)*unit<=.05
        fail = ~(inside&accurate)
        if tag=='base':
            before = fail
        # Differentiate the full mixture, including variations of the gate weights.
        def soft(x):
            return net(.99*x,x.new_full((len(x),1),.99))[0]
        pushed = torch.cat([torch.func.jvp(soft,(u,),(a,))[1]
                            for u,a in zip(p.split(256),v.split(256))])
        err = (pushed-v).norm(dim=1)
        out,vel = transfer(net,y,dy,pair)
        row = dict(tag=tag,**common,failed=int(fail.sum()),outside=int((~inside).sum()),
                   inaccurate=int((~accurate).sum()),soft_bad=int((err>=1.).sum()),
                   rescued=int((before&~fail).sum()),lost=int((~before&fail).sum()))
        row.update(summary('gap',(y[:,0]-y[:,1]).norm(dim=1)*unit))
        row.update(summary('velocity',(dy[:,0]-dy[:,1]).norm(dim=1)))
        row.update(summary('soft_velocity',err))
        row.update(summary('transition',(out-y).norm(dim=2)*unit))
        row.update(summary('chain',(vel-dy).norm(dim=2)))
        rows.append(row)
    return rows
