"""Account for Soft error inside and outside the original training candidate band."""
import argparse

import torch
from torch import nn

from chord_base import dataset
from chord_train import model
from flow_test import heldout
from origin_fit import digest
from pilot import OUT
from report import table
from verify import encode

POLICIES = ('raw','linear','quadratic')


def scores(s,policy):
    if policy=='raw':
        return s
    if policy=='linear':
        return 9*s
    if policy=='quadratic':
        # The leading score stays fixed. One competitor ahead by .5 costs 4 logits.
        gap = (s[:,None,:]-s[:,:,None]).relu()
        return s-16*gap.square().sum(2)
    raise ValueError(policy)


class WeightedGate(nn.Module):
    """Change Soft weights during denoising training and inference, never chart domains."""
    def __init__(self,gate,policy):
        super().__init__()
        self.gate,self.policy = gate,policy

    def forward(self,h):
        return scores(self.gate(h),self.policy)


def accounting(s,y,x,radius,policy):
    logits = scores(s,policy)
    take = s.argmax(1)
    if not torch.equal(take,logits.argmax(1)):
        raise ValueError('Winner changed')
    w = logits.softmax(1)
    err = (y-x[:,None])/radius
    within = s.amax(1,keepdim=True)-s<.5
    inside = (w*within)[:,:,None]
    outside = (w*~within)[:,:,None]
    a = (inside*err).sum(1)
    b = (outside*err).sum(1)
    z = a+b
    direct = ((w[:,:,None]*y).sum(1)-x)/radius
    torch.testing.assert_close(z,direct,atol=1.e-10,rtol=1.e-9)
    rms = lambda u:float(u.square().sum(1).mean().sqrt())
    return dict(soft=rms(z),hard=rms(err[torch.arange(len(x)),take]),
                inside=rms(a),outside=rms(b),cross=float(2*(a*b).sum(1).mean()),
                restricted=rms(a/inside.sum(1)),outer_weight=float(outside.sum()/len(x)),
                runner_up=float(w.topk(2).values[:,1].mean()),overlap=int((within.sum(1)>1).sum()),
                error_max=float(z.norm(dim=1).max()),failed=int((z.norm(dim=1)>.05).sum()))


@torch.no_grad()
def run(tag,root,data_seed,seed):
    dest = OUT/tag/f'{data_seed}_{seed}_soft.csv'
    if dest.exists():
        raise FileExistsError(dest)
    ds = dataset(data_seed)
    train = ds.high.double()
    radius = float((ds.high-ds.high.mean(0)).square().sum(1).mean().sqrt())
    tests = [(0,train),(451177,heldout(ds,451177).flatten(0,1).double())]
    rows = []
    for arm in ('residual','quarter'):
        net = model(root,data_seed,seed,'diffusion',arm).double().eval()
        for batch,x in tests:
            packets = []
            for a in x.split(512):
                h = encode(net,a)
                f,g = net.moe.expert_outputs(h)
                y = net.autoencoder.decode(f.flatten(0,1)).unflatten(0,g.shape)
                packets.append((net.moe.gate(h),y))
            s,y = [torch.cat(u) for u in zip(*packets)]
            meta = dict(data_seed=data_seed,seed=seed,arm=arm,test_seed=batch,n=len(x),
                        observations=digest(x),logits=digest(s),k=s.size(1))
            for policy in POLICIES:
                rows.append(dict(**meta,policy=policy,**accounting(s,y,x,radius,policy)))
    dest.parent.mkdir(exist_ok=True,parents=True)
    table(dest,rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('root')
    p.add_argument('--data-seed',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
