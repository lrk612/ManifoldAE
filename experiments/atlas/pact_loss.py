"""Train the original gate with frozen charts and no externally supplied labels."""
import copy

import torch
from torch.nn import functional as F

from optimization import optimize
from rank_route import lead


def exclusion(s,e):
    """One side must exclude each shared expert using an accurate alternative."""
    ok = (e.detach().amax(2)<=.05)
    # gap[...,k,j] is the worst deficit of challenger j against k on this edge.
    gap = (s.unsqueeze(-1)-s.unsqueeze(-2)).amax(2)
    choices = ok.unsqueeze(-2)&~torch.eye(s.size(-1),dtype=torch.bool,device=s.device)
    deficit = gap.masked_fill(~choices,torch.inf).amin((1,3))
    # If k is absent on either side no further displacement is required.
    hit = ((s.amax(3,keepdim=True)-s)<.5).any(2).all(1)
    eligible = hit&torch.isfinite(deficit)
    return torch.where(eligible,(.55+deficit).relu(),0.).sum(1).mean()


def fixed(s,label):
    y = label[:,:,None].expand(-1,-1,3).reshape(-1)
    return (.55-lead(s.flatten(0,2),y)).relu().mean()


def protect(s,e):
    """Penalize a bad expert approaching the best accurate decoder on a training frame."""
    ok = e.detach()<=.05
    best = s.masked_fill(~ok,-torch.inf).amax(1)
    rival = s.masked_fill(ok,-torch.inf).amax(1)
    return torch.where(ok.any(1),(.55+rival-best).relu(),0.).mean()


def fit(net,x,h,err,plan,mode,ts,cfg):
    torch.manual_seed(cfg.seed)
    gate = net.moe.gate
    net.requires_grad_(False)
    teacher = copy.deepcopy(gate)
    rate = x.new_tensor(.0005)
    opt = torch.optim.Adam([dict(params=gate.requires_grad_(True).parameters(),lr=rate)],
                           fused=True,capturable=x.is_cuda)
    b = cfg.batch
    pair = plan['pair']
    labels = torch.stack([plan['j'],plan['k']],1)
    base = net.autoencoder
    if b%6 or not len(pair):
        raise ValueError('Require batches divisible by six and nonempty pairs.')

    def step():
        opt.zero_grad(set_to_none=True)
        ids = torch.randint(len(pair),(b//6,),device=x.device)
        edge = pair[ids]
        q = h[edge].flatten(0,2)
        rows = torch.randint(len(h),(b,),device=x.device)
        clean,e = h[rows,0],err[rows,0]
        i = torch.randint(len(x),(b,),device=x.device)
        t = ts+(.99-ts)*torch.rand((b,1),device=x.device)
        noisy = base.encode(t*x[i]+(1.-t)*torch.randn_like(x[i]),t)
        near,old = teacher(torch.cat([clean,noisy])).chunk(2)
        logits,a,z = gate(torch.cat([q,clean,noisy])).chunk(3)
        s = logits.view(b//6,2,3,-1)
        if mode in ('matched','consistent'):
            risk = fixed(s,labels[ids])
        else:
            risk = exclusion(s,err[edge])
        stay = F.kl_div(a.log_softmax(1),near.softmax(1),reduction='batchmean')
        noise = F.kl_div(z.log_softmax(1),old.softmax(1),reduction='batchmean')
        failed = protect(a,e)
        loss = risk+stay+.25*noise+failed
        loss.backward()
        opt.step()
        return torch.stack([risk,stay,noise,failed]).detach()

    optimize(step,opt,[float(rate)],cfg.steps,mode,every=1000,floor=.01)
