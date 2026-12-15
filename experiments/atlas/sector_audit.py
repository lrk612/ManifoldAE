"""Check strong monotonicity and residual contraction on actual samples."""
import argparse
import torch

from cross_derivative import feature
from flow_test import heldout
from join_train import network
from origin_fit import digest
from pilot import OUT, prepare
from report import table


def audit(x,y,scale,block=384):
    x,y = x.double(),y.double()
    # Count distinct unordered pairs once. No training floor in this check.
    counts = torch.zeros(7,dtype=torch.int64,device=x.device)
    worst = [float('inf'),0.,0.,0.]
    ix = torch.arange(len(x),device=x.device)
    for start in range(0,len(x),block):
        stop = min(len(x),start+block)
        r = y-x
        def delta(left,right):
            diag = (left*right).sum(1)
            return (diag[start:stop,None]+diag[None,:]
                    -left[start:stop]@right.T-right[start:stop]@left.T)
        q = delta(x,x)
        good = (q>1.e-14*scale)&(ix[start:stop,None]<ix[None,:])
        div = q.clamp_min(1.e-14*scale)
        mono = 1.+delta(r,x)/div
        ratio = (delta(r,r).clamp_min(0)/div).sqrt()
        flip,small = (mono<=0)&good,(mono<.5)&good
        fail = (ratio>=1.)&good
        far = q>.01*scale
        counts += torch.stack([mask.sum() for mask in
                               (good,small,flip,fail,flip&far,fail&far,good&far)])
        if good.any():
            worst[0] = min(worst[0],float(mono.masked_fill(~good,torch.inf).amin()))
            worst[1] = max(worst[1],float(ratio.masked_fill(~good,0.).amax()))
            for i,m in enumerate((flip,fail)):
                worst[2+i] = max(worst[2+i],float((q.masked_fill(~m,0.).amax()/scale).sqrt()))
    result = dict(zip(('pairs','below','flip','rho_bad','flip_far','rho_far','far'),counts.tolist()))
    result.update(min_slope=worst[0] if result['pairs'] else '',max_rho=worst[1],
                  flip_radius=worst[2],rho_radius=worst[3])
    return result


def model(source,seed,arm,clean=False):
    if not clean:
        return network('joinSplit' if arm=='difference' else source,'lorenz',seed,arm)
    from pilot import load
    net = load('lorenz',f'joinClean/start/s{seed}')
    if arm=='difference':
        return load('lorenz',f'joinClean/difference/s{seed}')
    path = OUT/source/arm/f's{seed}'/'lorenz.pth'
    state = torch.load(path,map_location='cpu',weights_only=True)
    if not state['clean'] or (state['seed'],state['arm'])!=(seed,arm):
        raise ValueError('Wrong clean control')
    net.load_state_dict(state['model'])
    return net


@torch.no_grad()
def run(tag,source,seed,arms,clean=False):
    dest = OUT/tag/f'lorenz_{seed}_audit.csv'
    if dest.exists():
        raise FileExistsError(dest)
    ds,train,*_ = prepare('lorenz',1)
    scale = (train-train.mean(0)).square().sum(1).mean().double()
    tracks = heldout(ds).flatten(0,1)
    records = []
    for part,points in [('train',train),('test',tracks)]:
        x = points.double()
        signature = digest(x)
        for arm in arms:
            net = model(source,seed,arm,clean).double().eval()
            h = torch.cat([feature(net,chunk) for chunk in x.split(512)])
            logits = net.moe.gate(h)
            if arm==arms[0]:
                original = logits
            elif not torch.equal(logits,original):
                raise ValueError('Gate scores changed')
            mask = logits>logits.amax(1,keepdim=True)-.5
            for j,expert in enumerate(net.moe.experts):
                idx = mask[:,j]
                y = net.autoencoder.decode(expert(h[idx])[0])
                stats = audit(x[idx],y,scale)
                records.append(dict(seed=seed,part=part,clean=int(clean),arm=arm,expert=j,
                                    observations=signature,points=int(idx.sum()),**stats))
            print(seed,part,arm,sum(r['flip'] for r in records[-mask.size(1):]),flush=True)
    dest.parent.mkdir(exist_ok=True,parents=True)
    table(dest,records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('source')
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--arms',nargs='+',required=True)
    p.add_argument('--clean',action='store_true')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
