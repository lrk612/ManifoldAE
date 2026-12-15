"""Measure transfer on unseen trajectories, separately from unconditional samples."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import math

import torch

from cross_derivative import ARMS, EXTRA, feature
from cross_sample import replace_decoders
from flow_test import heldout
from origin_fit import digest
from origin_switch import assemble
from origin_report import DRAWS
from pilot import OUT, load, prepare
from core import phase2
from manifolds.run import SAMPLES
from manifolds.evaluate import wasserstein_distance
from report import table

ARMS_FLOW = ('start',*ARMS,*EXTRA)


def model(source,arm,seed,ts):
    if arm=='v7' and seed==1:
        return load('lorenz','base'),ts
    if arm not in ARMS_FLOW or seed==1:
        raise ValueError((arm,seed))
    net = assemble(source+'/global',source,'lorenz',seed)
    if arm!='start':
        replace_decoders(net.atlas,load('lorenz',f'{source}/{arm}/s{seed}'))
    return net,net.switch_time


@torch.no_grad()
def trajectory(net,tracks,radius):
    """Use observed displacements only. Do not count the gap between two tracks."""
    x = tracks.flatten(0,1)
    head = []
    for p in x.split(512):
        h = feature(net,p)
        f,g = net.moe.expert_outputs(h)
        y = net.autoencoder.decode(f.flatten(0,1)).unflatten(0,g.shape)
        soft = (y*g[:,:,None]).sum(1)
        hard = y[torch.arange(len(p)),g.argmax(1)]
        head.append((g.argmax(1),(soft-p).norm(dim=1)/radius,(hard-p).norm(dim=1)/radius))
    labels,soft,hard = [torch.cat(a).unflatten(0,tracks.shape[:2]) for a in zip(*head)]
    path,index = torch.where(labels[:,1:]!=labels[:,:-1])
    u,v = labels[path,index],labels[path,index+1]
    a,b = tracks[path,index],tracks[path,index+1]
    n = len(path)
    edges = []
    if n:
        # Forward at the source frame and reverse at the arrival frame.
        points = torch.cat((a,b))
        direction = torch.nn.functional.normalize(b-a,dim=1).repeat(2,1)
        def route(ids):
            def apply(t):
                f,_ = net.moe.expert_outputs(feature(net,t))
                return net.autoencoder.decode(f[torch.arange(len(ids)),ids])
            return apply
        first,second = route(torch.cat((u,v))),route(torch.cat((v,u)))
        y,dy = torch.func.jvp(first,(points,),(direction,))
        w,dw = torch.func.jvp(second,(points,),(direction,))
        across,da = torch.func.jvp(second,(y,),(dy,))
        def worst(delta):
            return delta.norm(dim=1).reshape(2,n).amax(0)
        val = dict(gap=worst(y-w)/radius,both=torch.maximum(worst(y-points),worst(w-points))/radius,
                   c1=worst(dy-dw),identity=worst(dy-direction),
                   across=worst(across-points)/radius,transition_c1=worst(da-dy))
        for k in range(n):
            edges.append(dict(path=int(path[k]),index=int(index[k]),src=int(u[k]),dst=int(v[k]),
                              **{key:float(t[k]) for key,t in val.items()}))
    summary = []
    for i in range(len(tracks)):
        summary.append(dict(path=i,frames=len(tracks[i]),switches=int((path==i).sum()),
                            active=int(labels[i].unique().numel()),hard_bad=int((hard[i]>.05).sum()),
                            hard=float(hard[i].square().mean().sqrt()),
                            soft=float(soft[i].square().mean().sqrt()),hard_max=float(hard[i].max())))
    return summary,edges


def evaluate(tag,source,seed):
    root = OUT/tag
    root.mkdir(exist_ok=True,parents=True)
    dst = root/f'tracks_{seed}.csv'
    if dst.exists():
        raise FileExistsError(dst)
    ds,x,_,ts,_ = prepare('lorenz',1)
    tracks = heldout(ds).double()
    radius = (x-x.mean(0)).square().sum(1).mean().sqrt().item()
    scores,switch = [],[]
    for arm in (('v7',) if seed==1 else ARMS_FLOW):
        net,_ = model(source,arm,seed,ts)
        atlas = net if seed==1 else net.atlas
        # Use the original adapter-free coordinates at the exact .99 endpoint.
        if seed!=1:
            atlas.autoencoder = atlas.autoencoder.backbone
        summary,edges = trajectory(atlas.double(),tracks,radius)
        meta = dict(seed=seed,arm=arm,radius=radius,tracks=digest(tracks))
        scores.extend(dict(**meta,**r) for r in summary)
        switch.extend(dict(**meta,**r) for r in edges)
        print(arm,len(edges),math.sqrt(sum(r['soft']**2 for r in summary)/len(summary)),flush=True)
    table(root/f'edges_{seed}.csv',switch)
    table(dst,scores)


@torch.no_grad()
def sample(tag,source,seed,arm,device):
    dst = OUT/tag/f'{arm}_{seed}.csv'
    dst.parent.mkdir(exist_ok=True,parents=True)
    if dst.exists():
        raise FileExistsError(dst)
    ds,x,truth,ts,_ = prepare('lorenz',1)
    net,clock = model(source,arm,seed,ts)
    net.to(device).eval()
    a = x[:256].to(device)
    t = a.new_full((len(a),1),.99)
    atlas = net if arm=='v7' else net.atlas
    f,p = atlas.moe.expert_outputs(feature(atlas,a))
    y = atlas.autoencoder.decode(f.flatten(0,1)).unflatten(0,p.shape)
    result,_ = phase2.sampling_prediction(net,.99*a,t,clock)
    soft = (p[:,:,None]*y).sum(1)
    torch.testing.assert_close(result,soft)
    jobs = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for draw in DRAWS:
            initial = torch.randn((SAMPLES,64),generator=torch.Generator().manual_seed(draw))
            for mode in ('soft','hard'):
                out = phase2.sample(net,ds,initial_noise=initial,num_samples=SAMPLES,steps=100,
                                    t_speciation=clock,hard=mode=='hard')[0]
                if not torch.isfinite(out).all():
                    raise ValueError('Nonfinite samples')
                native = ds.project_down(out.cpu().numpy())
                job = pool.submit(wasserstein_distance,truth.numpy(),native)
                meta = dict(seed=seed,arm=arm,mode=mode,draw=draw,n=SAMPLES,steps=100,switch=clock,
                            initial=digest(initial),soft_delta=float((result-soft).abs().max()))
                jobs.append((meta,job))
        table(dst,[dict(**r,w1=j.result()) for r,j in jobs])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('source')
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--sample',choices=('v7',*ARMS_FLOW))
    p.add_argument('--device',default='cuda')
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.sample:
        sample(args.tag,args.source,args.seed,args.sample,args.device)
    else:
        evaluate(args.tag,args.source,args.seed)
