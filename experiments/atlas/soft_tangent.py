"""Separate expert and routing terms of the Soft reconstruction derivative."""
import math

import torch


def _norm(columns):
    if len(columns)==1:
        return columns[0].norm(dim=1)
    a = torch.stack(columns,2)
    return torch.linalg.eigvalsh(a.transpose(1,2)@a)[:,-1].clamp_min(0).sqrt()


@torch.no_grad()
def tangent_terms(net,x,basis):
    """One JVP per column of an orthonormal tangent frame [batch,D,d]."""
    def forward(a):
        base = net.autoencoder
        h = base.encode(.99*a,a.new_full((len(a),1),.99))
        f,p = net.moe.expert_outputs(h)
        y = base.decode(f.flatten(0,1)).unflatten(0,p.shape)
        return p,y,(p[:,:,None]*y).sum(1)

    total,routing,branch,residual = [],[],[],[]
    for v in basis.unbind(2):
        (p,y,mix),(dp,dy,dmix) = torch.func.jvp(forward,(x,),(v,))
        # Subtracting the common output is valid since sum_k dp_k = 0.
        r = (dp[:,:,None]*(y-mix[:,None])).sum(1)
        b = (p[:,:,None]*dy).sum(1)
        total.append(dmix-v)
        routing.append(r)
        branch.append(b-v)
        residual.append(dmix-b-r)
    # A compact weighting can be zero inside the original measured overlap.
    if hasattr(net.moe,'probabilities'):
        h = net.autoencoder.encode(.99*x,x.new_full((len(x),1),.99))
        logits = net.moe.gate(h)
        overlap = (logits.amax(1,keepdim=True)-logits<.5).sum(1)>1
    else:
        overlap = (p>math.exp(-.5)*p.amax(1,keepdim=True)).sum(1)>1
    return _norm(total),_norm(routing),_norm(branch),_norm(residual),overlap


@torch.no_grad()
def audit_soft(net,x,scale,closed):
    """Use patch_audit's ordered unit tangent. All derivative errors are ratios."""
    if x.ndim!=2 or len(x)<(3 if closed else 2) or not math.isfinite(scale) or scale<=0:
        raise ValueError('Expected an ordered track and a positive finite scale.')
    parts = []
    for i in torch.arange(len(x),device=x.device).split(64):
        left,right = i-1,i+1
        if closed:
            left,right = left%len(x),right%len(x)
        else:
            left,right = left.clamp_min(0),right.clamp_max(len(x)-1)
        v = x[right]-x[left]
        v = v/v.norm(dim=1,keepdim=True)
        parts.append(tangent_terms(net,x[i],v[:,:,None]))
    total,routing,branch,residual,overlap = (torch.cat(col) for col in zip(*parts))
    if not torch.isfinite(torch.stack((total,routing,branch,residual))).all():
        raise ValueError('Nonfinite Soft derivative or undefined trajectory tangent.')
    result = dict(soft_n=len(x),overlap_n=int(overlap.sum()),product_max=float(residual.max()))
    for key,v in [('soft_d',total),('routing_',routing),('branch_',branch),
                  ('overlap_d',total[overlap]),('overlap_routing_',routing[overlap]),
                  ('overlap_branch_',branch[overlap])]:
        result[key+'max'] = float(v.max()) if len(v) else None
        result[key+'p95'] = float(v.quantile(.95)) if len(v) else None
    result['soft_bad'] = int((total>=1).sum())
    result['overlap_bad'] = int((total[overlap]>=1).sum()) if result['overlap_n'] else None
    return result
