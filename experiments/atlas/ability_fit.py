"""Train the existing gate from reconstruction errors on unordered training points."""
import argparse
import copy

import torch
from torch.nn import functional as F

from pilot import OUT, SHAPES, load, neighbors, prepare, save_state
from cross_derivative import feature, source
from origin_fit import digest
from optimization import optimize
from report import table

ARMS = ('point','set','local')
NAMES = (*SHAPES,'lorenz')


def checkpoint(name,seed):
    if name=='lorenz':
        return f'crossFlow/start/transfer/diffusion/s{seed}'
    return source(name,seed,'original','diffusion')


def weights(root,arm,seed,name,device='cpu'):
    before = load(name,checkpoint(name,seed),device).requires_grad_(False)
    if arm!='start':
        path = OUT/root/arm/f's{seed}'/f'{name}.pth'
        ck = torch.load(path,map_location=device,weights_only=True)
        if ck['source']!=checkpoint(name,seed) or ck['arm']!=arm:
            raise ValueError('Mismatched gate')
        before.moe.gate.load_state_dict(ck['gate'])
    return before


@torch.no_grad()
def evidence(net,x):
    radius = (x-x.mean(0)).square().sum(1).mean().sqrt()
    h = feature(net,x)
    f,_ = net.moe.expert_outputs(h)
    y = net.autoencoder.decode(f.flatten(0,1)).unflatten(0,f.shape[:2])
    errors = (y-x[:,None]).norm(dim=2)/radius
    return h,net.moe.gate(h),errors


@torch.no_grad()
def targets(score,err,nbr,tolerance,arm):
    # Where no chart works, do not supervise a fictitious valid chart.
    ok = err<=tolerance
    valid = ok.any(1)
    candidate = score>=score.amax(1,keepdim=True)-.5
    needs = valid & (candidate & ~ok).any(1)
    if arm=='point':
        teacher = score.masked_fill(~ok & valid[:,None],-torch.inf).softmax(1)
        return teacher,needs,valid
    # A set label leaves the choice among successful inverses to the gate.
    log_quality = torch.zeros_like(score)
    if arm=='local':
        # Of eight nearby observations, allow one atypical neighbor.
        risk = err[nbr].kthvalue(nbr.size(1)-1,dim=1).values
        log_quality = -torch.log1p((risk/tolerance).square())
    elif arm!='set':
        raise ValueError(arm)
    log_quality = log_quality.masked_fill(~ok & valid[:,None],-torch.inf)
    return log_quality,needs,valid


def objective(score,old,target,needs,arm):
    logp = score.log_softmax(1)
    if arm=='point':
        change = -(logp*target).sum(1)
    else:
        change = -torch.logsumexp(logp+target,1)
    keep = -(logp*old).sum(1)
    return torch.where(needs,change,keep).mean()


def train_gate(net,x,seed,arm,tolerance,steps=3000,batch=256):
    net.requires_grad_(False)
    h,logits,err = evidence(net,x)
    gate = net.moe.gate
    teacher,needs,valid = targets(logits,err,neighbors(x,8),tolerance,arm)
    prior = logits.softmax(1)
    owner = logits.argmax(1)
    idx = torch.arange(len(x),device=x.device)
    failed = err[idx,owner]>tolerance
    # If the constraint holds, preserve the entire neural gate bit-for-bit.
    if needs.any():
        torch.manual_seed(seed)
        gate.requires_grad_(True)
        lr = .0005
        opt = torch.optim.Adam(gate.parameters(),lr=x.new_tensor(lr),
                               fused=x.is_cuda,capturable=x.is_cuda)

        def step():
            opt.zero_grad(set_to_none=True)
            i = torch.randint(len(x),(batch,),device=x.device)
            loss = objective(gate(h[i]),prior[i],teacher[i],needs[i],arm)
            loss.backward()
            opt.step()
            return loss.detach()
        optimize(step,opt,[lr],steps,arm,floor=.01)
        gate.requires_grad_(False)
    fresh = gate(h)
    current = fresh.argmax(1)
    bad = err[idx,current]>tolerance
    return dict(observations=digest(x),old=digest(logits),new=digest(fresh),
                train_n=len(x),steps=steps if needs.any() else 0,batch=batch,tolerance=tolerance,
                target_n=int(needs.sum()),uncovered=int((~valid).sum()),failed=int(failed.sum()),
                rescued=int((failed&~bad).sum()),damaged=int((~failed&bad).sum()),
                changed=int((owner!=current).sum()),new_failed=int(bad.sum()),
                before_extra=int((logits>=logits.amax(1,keepdim=True)-.5).sum())-len(x),
                after_extra=int((fresh>=fresh.amax(1,keepdim=True)-.5).sum())-len(x))


def train(tag,name,seed,device,tolerance):
    base = weights(tag,'start',seed,name,device)
    x = prepare(name,base.data_seed)[1].to(device).contiguous()
    rows = []
    for arm in ARMS:
        dest = OUT/tag/arm/f's{seed}'/f'{name}.pth'
        dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            raise FileExistsError(dest)
        net = copy.deepcopy(base)
        info = train_gate(net,x,seed,arm,tolerance)
        for k,value in net.state_dict().items():
            if not k.startswith('moe.gate.') and not torch.equal(value,base.state_dict()[k]):
                raise ValueError('Changed frozen weights')
        print(arm,name,info,flush=True)
        record = dict(arm=arm,name=name,seed=seed,data_seed=base.data_seed,source=checkpoint(name,seed),**info)
        rows.append(record)
        save_state(dest,dict(**record,gate=net.moe.gate.state_dict()))
    table(OUT/tag/f'{name}_{seed}_train.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('name',choices=NAMES)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--tolerance',type=float,default=.05)
    args = p.parse_args()
    torch.set_num_threads(1)
    train(args.tag,args.name,args.seed,args.device,args.tolerance)
