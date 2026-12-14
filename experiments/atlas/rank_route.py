"""Train alternative chart coverage before moving a branch of a high-rank pair."""
import argparse
import copy
import math

import torch
from torch.nn import functional as F

from arc_search import knots,pack
from connected_fit import inputs
from corridor_eval import restore
from coverage_probe import checkpoint
from learn import experts
from optimization import optimize
from pilot import OUT,save_state
from report import table
from scale_data import training
from step_eval import arguments
from verify import encode


ARMS = ('receiver','high','random','low')


def lead(scores,labels):
    """Signed lead over the strongest other expert. Its gradient also works at Top1."""
    index = labels[:,None]
    return scores.gather(1,index)[:,0]-scores.scatter(1,index,-torch.inf).amax(1)


def transfer(logits,error,labels):
    # Each pair contains two edges with three states each. The teacher gives one label per edge.
    valid = (error.detach()<=.05).reshape(-1,6).all(1)
    margin = lead(logits,labels).reshape(-1,6)
    penalty = (.55-margin).relu().mean(1)
    return (penalty*valid).mean()


def selected(bank,ix):
    return bank['pair'][ix],torch.stack([bank['j'][ix],bank['k'][ix]],1)


def fit(net,x,points,h,bank,arm,unit,ts,cfg):
    torch.manual_seed(cfg.seed)
    net.requires_grad_(False)
    base,moe = net.autoencoder,net.moe
    teacher = copy.deepcopy(moe)
    clean = encode(net,x)
    p = moe.gate(clean).softmax(1)
    b = cfg.batch
    row = torch.arange(b,device=x.device)
    index = bank['high' if arm=='receiver' else arm]
    if b%6:
        raise ValueError('Batch size must be a multiple of six.')
    rates = [.00025,.0005]
    groups = [dict(params=m.requires_grad_(True).parameters(),lr=x.new_tensor(rate))
              for m,rate in zip((moe.experts,moe.gate),rates)]
    opt = torch.optim.Adam(groups,fused=True,capturable=x.is_cuda)
    phase = x.new_zeros(())

    def refresh(fraction):
        if arm!='receiver' and fraction>=1./3:
            phase.fill_(1.)

    def step():
        opt.zero_grad(set_to_none=True)
        i = torch.randint(len(x),(b,),device=x.device)
        idx = index[torch.randint(len(index),(b//6,),device=x.device)]
        pair,label = selected(bank,idx)
        y = points[pair].flatten(0,2)
        g = h[pair].flatten(0,2)
        k = label[:,:,None].expand(-1,-1,3).reshape(-1)
        t = ts+(.99-ts)*torch.rand((b,1),device=x.device)
        noisy = base.encode(t*x[i]+(1.-t)*torch.randn_like(x[i]),t)
        old = teacher.gate(noisy).softmax(1)
        noisy_k = (old.cumsum(1)<torch.rand((b,1),device=x.device)).sum(1).clamp_max(old.size(1)-1)
        target = base.decode(experts(teacher,noisy)[0][row,noisy_k])
        features = torch.cat([clean[i],g,noisy])
        a,z,v = experts(moe,features)[0].chunk(3)
        logits,s,noise_logits = moe.gate(features).chunk(3)
        pred = base.decode(a.flatten(0,1)).view(b,-1,x.size(1))
        assigned,noise_out = base.decode(torch.cat([z[row,k],v[row,noisy_k]])).chunk(2)
        rec = ((pred-x[i,None]).square().sum(2)*p[i]).sum(1).mean()*unit**2
        distill = (noise_out-target).square().sum(1).mean()*unit**2
        residual = assigned-y
        err2 = residual.square().sum(1)*unit**2
        # Learn a usable overlap at each of the two endpoints and their midpoint.
        jump = residual.view(-1,3,x.size(1)).diff(dim=1)
        length = y.view(-1,3,x.size(1)).diff(dim=1).square().sum(2)
        overlap = err2.mean()+.05**2*(jump.square().sum(2)/length.clamp_min(1.e-10/unit**2)).mean()
        redirect = transfer(s,err2.detach().sqrt(),k)
        stay = F.kl_div(logits.log_softmax(1),p[i],reduction='batchmean')
        noise = F.kl_div(noise_logits.log_softmax(1),old,reduction='batchmean')
        loss = rec+.1*distill+overlap+.05**2*phase*(redirect+stay+.25*noise)
        loss.backward()
        opt.step()
        return torch.stack([rec,overlap,redirect,stay]).detach()

    optimize(step,opt,rates,cfg.steps,'route',anneal=refresh,every=1000,floor=.01)


@torch.no_grad()
def audit(net,points,h,bank,index,unit):
    pair,labels = selected(bank,index)
    k = labels[:,:,None].expand(-1,-1,3).reshape(-1)
    y = points[pair].flatten(0,2)
    g = h[pair].flatten(0,2)
    scores = net.moe.gate(g)
    margin = lead(scores,k).view(-1,6)
    owner = scores.argmax(1)
    src = labels[:,1,None].expand(-1,6).reshape(-1)
    leave = (scores.max(1).values-scores.gather(1,src[:,None])[:,0]).view(-1,6)
    err = []
    for q,a,b in zip(g.split(512),k.split(512),y.split(512)):
        v = experts(net.moe,q)[0][torch.arange(len(q),device=q.device),a]
        err.append((net.autoencoder.decode(v)-b).norm(dim=1)*unit)
    ready = torch.cat(err).view(-1,6).amax(1)<=.05
    passed = margin.amin(1)>.5
    return dict(n=len(index),ready=int(ready.sum()),exited=int((leave[:,:3].amin(1)>=.5).sum()),
                target=int((owner==k).view(-1,6).all(1).sum()),
                clear=int(passed.sum()),accepted=int((ready&passed).sum()))


def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    base,_,x,scale,ts,_ = inputs(cfg)
    initial = restore(cfg,base,'grow_wide')
    state = checkpoint(OUT/cfg.models/'grow_wide'/f'{cfg.name}.pth')
    raw = checkpoint(OUT/cfg.bank/'selected.pth')
    if (raw['name'],raw['start'],raw['models'])!=(cfg.name,cfg.start,cfg.models):
        raise ValueError('Unmatched candidate bank.')
    bank = {k:v.to(x.device) for k,v in raw['bank'].items()}
    tracks = [p.to(x.device,torch.double) for p in training(cfg,x,tracks_only=True)]
    points = knots(pack(tracks)[2],2).to(x)
    unit = scale/math.sqrt(x.size(1))
    with torch.no_grad():
        h = torch.cat([encode(initial,p) for p in points.flatten(0,1).split(1024)]).view(len(points),3,-1)
        owner = initial.moe.gate(h.flatten(0,1)).argmax(1).view(len(points),3)
        if not (owner[bank['pair']]==bank['k'][:,None,None]).all():
            raise ArithmeticError('Starting assignments differ.')
    rows = []
    for arm in ['start',*cfg.arms]:
        print(arm,flush=True)
        model = copy.deepcopy(initial)
        if arm!='start':
            fit(model,x,points,h,bank,arm,unit,ts,cfg)
        for key,v in model.state_dict().items():
            if key.startswith('autoencoder.') or (arm=='receiver' and key.startswith('moe.gate.')):
                if not torch.equal(v,initial.state_dict()[key]):
                    raise ArithmeticError('Changed a frozen module.')
        folder = dest/arm
        folder.mkdir()
        save_state(folder/f'{cfg.name}.pth',dict(state,model=model.state_dict(),
                   corridor=dict(mode=arm,start=cfg.start,models=cfg.models,seed=cfg.seed,
                                 bank=cfg.bank,steps=cfg.steps,batch=cfg.batch)))
        for label in ('high','random','low'):
            rec = audit(model,points,h,bank,bank[label],unit)
            rows.append(dict(tag=arm,subset=label,**rec))
            print(rows[-1],flush=True)
    table(dest/'assign.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True)
    p.add_argument('--bank',required=True)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--batch',type=int,default=120)
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    run(arguments(parser=p))
