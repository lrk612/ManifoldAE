"""Probe unsampled gaps by fitting local quadratic patches on training observations."""
import argparse
import torch

from pilot import OUT, prepare, load, neighbors
from verify import encode
from report import table


def midpoints(x,idx,d):
    """Fit the normal displacement as a quadratic function of tangent coordinates."""
    dx = x[idx]-x[:,None]
    _,_,vh = torch.linalg.svd(dx-dx.mean(1,keepdim=True),full_matrices=False)
    u = dx@vh[:,:d].transpose(1,2)
    i,j = torch.triu_indices(d,d,device=x.device)
    # Include the linear terms to compensate for a tilted estimated plane.
    columns = torch.cat((u,u[:,:,i]*u[:,:,j]),dim=-1)
    coeff = torch.linalg.pinv(columns,rtol=1e-5)@dx
    curvature = columns[:,:,d:]@coeff[:,d:]
    return x[:,None]+dx*.5-curvature*.25


@torch.no_grad()
def evaluate(net,x,k=40):
    moe = net.moe
    d = moe.experts[0].encoder[-1].out_features
    if k<d*(d+3)//2:
        raise ValueError('Too few points for a local quadratic fit.')
    anchors = neighbors(x,k)
    radius = (x-x.mean(0)).square().sum(1).mean().sqrt()
    # Compute the geometry in a numerically resolved orthonormal basis.
    a = x.mean(0)
    _,sigma,v = torch.linalg.svd(x-a,full_matrices=False)
    axes = v[sigma>sigma.max()*1.e-6]
    obs = (x-a)@axes.T
    # Thousands of small least-squares solves are much faster on CPU. Only the
    # low-rank local coordinates move between devices, not the decoded samples.
    middle = midpoints(obs.cpu(),anchors.cpu(),d).to(x.device)@axes+a

    def residual(pts):
        h = encode(net,pts)
        scores = moe.gate(h)
        active = scores.amax(1,keepdim=True)-scores<.5
        body = torch.stack([e(h)[0] for e in moe.experts],1)
        y = net.autoencoder.decode(body.flatten(0,1)).unflatten(0,body.shape[:2])
        return active,y-pts[:,None]

    mask,baseline = residual(x)
    maximum = x.new_zeros(moe.n_experts)
    ratio = torch.zeros_like(maximum)
    bad,total = 0,0
    for start in range(0,len(x),64):
        p = middle[start:start+64]
        active,r = residual(p.flatten(0,1))
        active = active.unflatten(0,p.shape[:2])
        r = r.unflatten(0,p.shape[:2])
        error = (r.norm(dim=-1)*active)/radius
        maximum = torch.maximum(maximum,error.amax((0,1)))
        dist = (p-x[start:start+64,None]).norm(dim=-1)
        common = active&mask[start:start+64,None]&(dist[...,None]>1.e-6*radius)
        change = (r-baseline[start:start+64,None]).norm(dim=-1)/dist[...,None].clamp_min(1.e-10)
        ratio = torch.maximum(ratio,(change*common).amax((0,1)))
        bad += (error.amax(-1)>.05).sum()
        total += len(active)*k
    if not torch.isfinite(maximum+ratio).all():
        raise FloatingPointError('Invalid bridge probe.')
    return dict(probes=total,above_threshold=int(bad),max_error=float(maximum.max()),
                max_change=float(ratio.max()),passed=int(maximum.max()<=.05 and ratio.max()<1))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tags',nargs='+')
    p.add_argument('--device',default='cuda')
    p.add_argument('--nn',type=int,default=40)
    args=p.parse_args()
    torch.set_num_threads(1)
    for tag in args.tags:
        for file in sorted((OUT/tag).glob('*.pth')):
            name=file.stem
            net=load(name,tag).double().to(args.device)
            x=prepare(name,net.data_seed)[1].double().to(args.device)
            row=dict(tag=tag,name=name,nn=args.nn,seed=net.data_seed,**evaluate(net,x,args.nn))
            folder=OUT/'bridges'/tag
            folder.mkdir(exist_ok=True,parents=True)
            print(row,flush=True)
            table(folder/f'{name}_{args.nn}.csv',[row])
