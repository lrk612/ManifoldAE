"""Does training both charts on the same graph edge create usable overlap?"""
import argparse
import copy
import math
from concurrent.futures import ThreadPoolExecutor

import torch

from ability_fit import weights
from ability_sample import changed_model, reference, verify_soft
from chart_boundary import probe
from core import phase2
from cross_derivative import feature, local
from cross_flow_eval import trajectory
from flow_test import heldout
from manifolds.evaluate import wasserstein_distance
from manifolds.run import SAMPLES
from optimization import optimize
from origin_fit import digest
from origin_report import DRAWS
from pilot import OUT, neighbors, prepare, save_state
from report import table

ARMS = ('owner','dual','flex_owner','flex_dual')


def crossing(owner,nbr):
    i = torch.arange(len(nbr),device=nbr.device)[:,None].expand_as(nbr)
    selected = owner[i]!=owner[nbr]
    edges = torch.stack((i[selected],nbr[selected]),1).sort(1).values.unique(dim=0)
    if not len(edges):
        raise ValueError('No switches on the training graph')
    return edges


def assignments(ids,owner,dual):
    # Each row has the same source expert twice. Controls duplicate its own
    # endpoint instead of adding a target outside its Top1 region.
    pair = torch.cat((ids,ids.flip(1)))
    return (pair if dual else pair[:,:1].expand(-1,2)),owner[pair[:,0]]


def fit(net,x,seed,arm,steps=3000,batch=128):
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
    flexible = arm.startswith('flex')
    dual = arm.endswith('dual')
    layers,rates = [dec,[base.decoder]],[.00015,.00004]
    if flexible:
        layers.append(enc)
        rates.append(.00004)
    groups = [dict(params=[p for m in modules for p in m.requires_grad_(True).parameters()],
                   lr=x.new_tensor(lr)) for modules,lr in zip(layers,rates)]
    opt = torch.optim.Adam(groups,fused=x.is_cuda,capturable=x.is_cuda)
    torch.manual_seed(seed)

    def step():
        opt.zero_grad(set_to_none=True)
        a = torch.randint(len(idx),(batch,),device=x.device)
        ij = edges[torch.randint(len(edges),(batch//4,),device=x.device)]
        q,u = assignments(ij,owner,dual)
        pts = torch.cat((idx[a],q.flatten()))
        branch = torch.cat((k[a],u.repeat_interleave(2)))
        z = local(enc,branch,h[pts,None])
        y = base.decode(local(dec,branch,z)[:,0])
        err = (y-x[pts]).square().sum(1)/scale
        regular = err[:batch].mean()
        border = err[batch:].mean()
        loss = regular+.5*border
        loss.backward()
        opt.step()
        return torch.stack((regular,border)).detach()

    optimize(step,opt,rates,steps,arm,floor=.01)
    net.requires_grad_(False)
    if not torch.equal(net.moe.gate(feature(net,x)),scores):
        raise ValueError('Partition changed')
    return dict(edges=len(edges),candidates=len(idx),gate=digest(scores),graph=digest(edges),
                observations=digest(x),steps=steps,batch=batch)


def network(tag,seed,arm,device='cpu'):
    net = weights('abilityFit','set',seed,'lorenz',device)
    if arm=='start':
        return net
    ck = torch.load(OUT/tag/arm/f's{seed}.pth',map_location=device,weights_only=True)
    if (ck['arm'],ck['seed'])!=(arm,seed):
        raise ValueError('Checkpoint mismatch')
    for key,v in net.state_dict().items():
        if '.decoder.' in key or (arm.startswith('flex') and key.startswith('moe.experts.')):
            continue
        if not torch.equal(ck['model'][key],v):
            raise ValueError(key)
    net.load_state_dict(ck['model'])
    return net


def train(tag,seed,device):
    x = prepare('lorenz',1)[1].to(device).contiguous()
    base = network(tag,seed,'start',device)
    info = []
    for arm in ARMS:
        path = OUT/tag/arm/f's{seed}.pth'
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(exist_ok=True,parents=True)
        net = copy.deepcopy(base)
        meta = dict(seed=seed,arm=arm,**fit(net,x,seed,arm))
        save_state(path,dict(**meta,model=net.state_dict()))
        network(tag,seed,arm)
        info.append(meta)
    table(OUT/tag/f'lorenz_{seed}_train.csv',info)


@torch.no_grad()
def evaluate(tag,seed):
    ds,x,*_ = prepare('lorenz',1)
    radius = float((x-x.mean(0)).square().sum(1).mean().sqrt())
    tracks = heldout(ds).double()
    rows = []
    for arm in ('start',*ARMS):
        net = network(tag,seed,arm).double()
        summary,edges = trajectory(net,tracks,radius)
        order = [(r['path'],r['index'],r['src'],r['dst']) for r in edges]
        if arm=='start':
            original = order
        if order!=original:
            raise ValueError('Different switch edges')
        ties = list(probe({'base':net},tracks,math.sqrt(x.size(1))/radius))
        hermite, = [r for r in ties if r['policy']=='hermite']
        hermite.pop('tag')
        m = dict(seed=seed,arm=arm,tracks=digest(tracks),failed=sum(r['hard_bad'] for r in summary),
                 hard_max=max(r['hard_max'] for r in summary),**hermite)
        for mode in ('hard','soft'):
            m[mode] = math.sqrt(sum(r[mode]**2 for r in summary)/len(summary))
        for k in ('gap','c1','identity','both','transition_c1','across'):
            vals = torch.tensor([e[k] for e in edges],dtype=torch.double)
            m[k+'_p95'] = float(vals.quantile(.95))
            m[k+'_max'] = float(vals.max())
        m['across_bad'] = sum(r['across']>.05 for r in edges)
        worst = max(edges,key=lambda r:r['both'])
        m.update({k:worst[k] for k in ('path','index','src','dst')})
        rows.append(m)
        print(arm,m['fail'],m['tie_fail'],m['hard'],m['soft'],flush=True)
    table(OUT/tag/f'lorenz_{seed}_audit.csv',rows)


@torch.no_grad()
def sample(tag,seed,device,arm):
    ds,x,truth,*_ = prepare('lorenz',1)
    net,_ = changed_model('lorenz',seed,'abilityFit','set')
    expert = network(tag,seed,arm)
    net.atlas.autoencoder.backbone.load_state_dict(expert.autoencoder.state_dict())
    net.atlas.moe.load_state_dict(expert.moe.state_dict())
    net.to(device).eval()
    delta = verify_soft(net,x[:256].to(device))
    paired = reference('lorenz',seed)
    jobs = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for draw in DRAWS:
            noise = torch.randn((SAMPLES,64),generator=torch.Generator().manual_seed(draw))
            for mode in ('soft','hard'):
                base = paired[draw,mode]
                if digest(noise)!=base['initial'] or net.switch_time!=float(base['switch']):
                    raise ValueError('Different generation protocol')
                out = phase2.sample(net,ds,initial_noise=noise,num_samples=SAMPLES,steps=100,
                                    t_speciation=net.switch_time,hard=mode=='hard')[0]
                if not torch.isfinite(out).all():
                    raise FloatingPointError('Invalid samples')
                native = ds.project_down(out.cpu().numpy())
                job = pool.submit(wasserstein_distance,truth.numpy(),native)
                jobs.append((dict(seed=seed,arm=arm,mode=mode,draw=draw,initial=digest(noise),
                                  n=SAMPLES,steps=100,switch=net.switch_time,soft_delta=delta),job))
        table(OUT/tag/f'lorenz_{seed}_{arm}_w1.csv',[dict(**r,w1=j.result()) for r,j in jobs])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--sample',choices=ARMS)
    p.add_argument('--eval',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.sample:
        sample(args.tag,args.seed,args.device,args.sample)
    elif args.eval:
        evaluate(args.tag,args.seed)
    else:
        train(args.tag,args.seed,args.device)
