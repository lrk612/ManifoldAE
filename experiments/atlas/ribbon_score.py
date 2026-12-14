"""Evaluate a bank of gates on shared, frozen chart codes and inverses."""
import copy

import torch

from arc_eval import sanity
from step_eval import explicit
from verify import encode


def failures(points,residual,support,block=256):
    """Count test-only residual secant failures. Support is [model, point, chart]."""
    if block<1 or residual.shape!=(*support.shape[1:],points.size(1)) or len(points)!=support.size(1):
        raise ValueError('Unpaired chart residuals and domains.')
    totals = torch.zeros(len(support),device=points.device,dtype=torch.long)
    for k,mask in enumerate(support.unbind(2)):
        union = mask.any(0)
        x,r,m = points[union],residual[union,k],mask[:,union]
        for a in range(0,len(x),block):
            def dist(v):
                return torch.cdist(v[a:a+block],v[a:],compute_mode='donot_use_mm_for_euclid_dist')
            dx = dist(x)
            bad = torch.triu((dx>1.e-12)&(dist(r)>=dx),diagonal=1)
            # Reuse the distances for every gate. Both ends must belong to its domain.
            for u,flags in enumerate(m):
                totals[u] += (bad&flags[a:a+block,None]&flags[None,a:]).sum()
    return totals


@torch.no_grad()
def scores(bank,path,x,scale,ts):
    """Same RMS, switch and Soft checks as arc_eval. Only the gate may vary."""
    if 'normal' not in bank or path.ndim!=3 or not path.numel() or x.ndim!=2 or x.size(1)!=path.size(2):
        raise ValueError('Expected normal reference and nonempty trajectories.')
    for model in bank.values():
        model.eval()
    ref = bank['normal']
    K = len(ref.moe.experts)
    points = path.flatten(0,1)
    residuals,logits,errors = [],[],[]
    for batch in points.split(512):
        h = encode(ref,batch)
        raw = torch.stack([net.moe.gate(h) for net in bank.values()])
        f,z = zip(*(e(h) for e in ref.moe.experts))
        d = z[0].size(1)
        y = ref.autoencoder.decode(torch.stack(f,1).flatten(0,1)).unflatten(0,(len(batch),K))
        residuals.append(y-batch[:,None])
        logits.append(raw)
        errors.append(torch.stack([((y*s.softmax(1)[...,None]).sum(1)-batch).square().mean(1)
                                   for s in raw]))
    s = torch.cat(logits,1)
    residual = torch.cat(residuals)
    if not torch.isfinite(s).all() or not torch.isfinite(residual).all():
        raise ValueError('Nonfinite logits or decoded values.')
    used = s.amax(2,keepdim=True)-s<.5
    before = used[list(bank).index('normal')]
    bad = failures(points,residual,used).tolist()
    owner = s.argmax(2)
    labels = owner.unflatten(1,path.shape[:2])
    switches = (labels[:,:,1:]!=labels[:,:,:-1]).sum((1,2)).tolist()
    error = residual.square().mean(2).sqrt().cpu()*scale
    soft = torch.cat(errors,1).cpu().mean(1).sqrt()*scale
    rows = []
    for i,(tag,net) in enumerate(bank.items()):
        chosen = error.gather(1,owner[i].cpu()[:,None])
        support = int(used[i].sum())
        small = copy.deepcopy(net).float()
        rows.append(dict(tag=tag,K=K,d=d,n=len(points),hard=float(chosen.square().mean().sqrt()),
                         soft=float(soft[i]),switches=switches[i],secants=bad[i],support=support,
                         overlap=support-len(points),lost_overlap=int((before&~used[i]).sum()),
                         gained_overlap=int((~before&used[i]).sum()),soft_check=sanity(small,points[:128].float()),
                         noisy_check=explicit(small,x[:128].float(),ts)))
    return rows
