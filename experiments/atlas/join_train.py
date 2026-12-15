"""Match secants on crossing edges and derivatives of the chart transitions."""
import argparse

import torch

from ability_bridge import assignments, crossing
from ability_fit import NAMES, weights
from cross_derivative import feature, local, transfer_loss
from optimization import optimize
from origin_fit import digest
from pilot import OUT, neighbors, prepare, save_state
from report import table

ARMS = ('dual','secant','transfer','joint','anchor','anchored')
SPLIT = ('common','difference')


def constraints(arm):
    if arm not in ARMS+SPLIT:
        raise ValueError(arm)
    return (arm in ('secant','joint','anchored',*SPLIT),arm in ('transfer','joint','anchored'),
            arm in ('anchor','anchored'))


def slope(residual,points,scale,part=None):
    # Both endpoints went through the same local coordinate map.
    jump = residual[:,1]-residual[:,0]
    den = (points[:,1]-points[:,0]).square().sum(1)
    if part is not None:
        # assignments() reverses the edge for the second expert.
        # Var(delta R) + squared bias of the mean = mean squared error.
        left,reverse = jump.chunk(2)
        if part=='common':
            jump = .5*(left-reverse)
        elif part=='difference':
            jump = .5*(left+reverse)
        else:
            raise ValueError(part)
        den = den[:len(jump)]
    num = jump.square().sum(1)
    return (num/den.clamp_min(.00001*scale)).mean()


@torch.no_grad()
def replay(net,x,n,seed,adapter,clock):
    """Independent noisy training examples. The gate and the shared encoder stay frozen."""
    rng = torch.Generator(device=x.device).manual_seed(seed+10000)
    ids = torch.randint(len(x),(n,),generator=rng,device=x.device)
    t = clock+(.99-clock)*torch.rand((n,1),generator=rng,device=x.device)
    xt = x[ids]*t+(1-t)*torch.randn((n,x.shape[1]),generator=rng,device=x.device)
    h = net.autoencoder.encode(xt,t)+adapter(xt,t)
    f,g = net.moe.expert_outputs(h)
    y = net.autoencoder.decode(f.flatten(0,1)).unflatten(0,g.shape)
    # Average weight one. Let both clean branches change at the endpoint.
    w = 2*(.99-t)/(.99-clock)
    return h,g*w,y


def retention(net,bank,index,scale):
    h,w,target = [v[index] for v in bank]
    f,_ = net.moe.expert_outputs(h)
    y = net.autoencoder.decode(f.flatten(0,1)).unflatten(0,w.shape)
    return ((y-target).square().sum(2)*w).sum(1).mean()/scale


def fit(net,x,seed,arm,adapter=None,clock=None,steps=3000,batch=128,*,extra=None,edge_loss=None,
        tail_loss=None):
    use_s,use_t,use_a = constraints(arm)
    net.requires_grad_(False)
    h = feature(net,x)
    scores = net.moe.gate(h)
    owner = scores.argmax(1)
    idx,k = (scores>=scores.amax(1,keepdim=True)-.5).nonzero().T
    edges = crossing(owner,neighbors(x,8))
    scale = (x-x.mean(0)).square().sum(1).mean()
    enc = [m.encoder for m in net.moe.experts]
    dec = [m.decoder for m in net.moe.experts]
    base = net.autoencoder
    d = enc[0][-1].out_features
    eye = torch.eye(d,device=x.device,dtype=x.dtype)*.008
    delta = torch.cat([x.new_zeros(1,d),eye,-eye])
    bank = replay(net,x,len(idx),seed,adapter,clock) if use_a else None
    guard = extra(net,x,h,idx,k,scale,seed) if extra else None
    penalty = edge_loss(net,x,edges,scale) if edge_loss else None
    layers,rates = [dec,[base.decoder],enc],[.00015,.00004,.00004]
    groups = [dict(params=[p for m in modules for p in m.requires_grad_(True).parameters()],
                   lr=x.new_tensor(lr)) for modules,lr in zip(layers,rates)]
    opt = torch.optim.Adam(groups,fused=x.is_cuda,capturable=x.is_cuda)
    torch.manual_seed(seed)

    def step():
        opt.zero_grad(set_to_none=True)
        a = torch.randint(len(idx),(batch,),device=x.device)
        choice = torch.randint(len(edges),(batch//4,),device=x.device)
        ij = edges[choice]
        q,u = assignments(ij,owner,True)
        pts = torch.cat((idx[a],q.flatten()))
        branch = torch.cat((k[a],u.repeat_interleave(2)))
        z = local(enc,branch,h[pts,None])
        y = base.decode(local(dec,branch,z)[:,0])
        residual = y-x[pts]
        err = residual.square().sum(1)/scale
        clean,border = err[:batch].mean(),err[batch:].mean()
        zero = clean.new_zeros(())
        part = arm if arm in SPLIT else None
        s = slope(residual[batch:].reshape(len(q),2,-1),x[q],scale,part) if use_s else zero
        p,t = zero,zero
        if use_t:
            # Both directions of each observed crossing. Start at each expert's own point.
            p,t = transfer_loss(net,z[batch::2,0],u,owner[q[:,1]],delta,scale)
        a_loss = retention(net,bank,a,scale) if use_a else zero
        loss = clean+.5*border+.01*s+.2*p+.0025*t+a_loss
        if penalty is not None:
            loss = loss+penalty(choice,u,s)
        if tail_loss is not None:
            loss = loss+tail_loss(err,batch)
        if guard is not None:
            extra_loss = guard.loss(net,h,a)
            loss = loss+extra_loss
        loss.backward()
        opt.step()
        return torch.stack((clean,border,s,p,t,a_loss,extra_loss if guard else zero)).detach()

    def update(s):
        if hasattr(guard,'refresh') and round(s*steps)%500==0:
            guard.refresh(s)
    optimize(step,opt,rates,steps,arm,floor=.01,anneal=update if guard else None)
    net.requires_grad_(False)
    if not torch.equal(net.moe.gate(feature(net,x)),scores):
        raise ValueError('Partition changed')
    return dict(edges=len(edges),candidates=len(idx),gate=digest(scores),graph=digest(edges),
                observations=digest(x),steps=steps,batch=batch,bank=digest(bank[0]) if use_a else '',
                clock=clock if use_a else '',secant=.01*use_s,position=.2*use_t,
                derivative=.0025*use_t,retain=int(use_a))


def location(tag,name,seed,arm):
    return OUT/tag/arm/f's{seed}'/f'{name}.pth'


def network(source,name,seed,arm,device='cpu'):
    base = weights('abilityFit','set',seed,name,device)
    if arm=='start':
        return base
    ck = torch.load(location(source,name,seed,arm),map_location=device,weights_only=True)
    if (ck['name'],ck['seed'],ck['arm'],ck['data_seed'])!=(name,seed,arm,base.data_seed):
        raise ValueError('Checkpoint mismatch')
    for key,v in base.state_dict().items():
        if not key.startswith(('moe.experts.','autoencoder.decoder.')) and not torch.equal(v,ck['model'][key]):
            raise ValueError(key)
    base.load_state_dict(ck['model'])
    return base


def run(args):
    name,seed,arm = args.name,args.seed,args.arm
    dst = location(args.tag,name,seed,arm)
    summary = OUT/args.tag/f'{name}_{seed}_{arm}_train.csv'
    if dst.exists() or summary.exists():
        raise FileExistsError(dst)
    net = network(args.tag,name,seed,'start',args.device)
    x = prepare(name,net.data_seed)[1].to(args.device).contiguous()
    adapter,clock = None,None
    if constraints(arm)[2]:
        from ability_sample import changed_model
        if seed==29:
            raise ValueError('No noise adapter on the second projection')
        calibrated,_ = changed_model(name,seed,'abilityFit','set')
        adapter = calibrated.atlas.autoencoder.adapter.to(args.device)
        clock = calibrated.switch_time
    meta = fit(net,x,seed,arm,adapter,clock,args.steps)
    row = dict(name=name,seed=seed,data_seed=net.data_seed,arm=arm,**meta)
    dst.parent.mkdir(exist_ok=True,parents=True)
    save_state(dst,dict(model=net.state_dict(),**row))
    network(args.tag,name,seed,arm)
    table(summary,[row])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('name',choices=NAMES)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--arm',choices=ARMS+SPLIT,required=True)
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(p.parse_args())
