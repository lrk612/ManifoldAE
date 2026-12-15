"""Frozen v7 transfer. Read a separate run, never modify that run or its data."""
import argparse
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from report import HERE,table
from echo_gate import cycle,fit,risk,penalty
from echo_time import temper
from core.model import BottleneckNet,MoE_BottleneckNet
from core.run import check_backbone
from pde.evaluate import SAMPLES,generation_distance,sample
from timeseries.data import GROUP
from timeseries.dimension import geometry
from timeseries.series import load_data
from timeseries.temporal import TemporalNet


ARMS = ('prior','cycle','metric')
DRAWS = (20261129,20261130,20261201)


def signature(x):
    return sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def checkpoint(ds,d,archive):
    folder = (archive/'log'/'timeseries'/GROUP[ds.name]/ds.name/
              f'x{ds.width}_z64'/'seed1')
    base = TemporalNet(ds.C) if GROUP[ds.name]=='cnn' else BottleneckNet(ds.width)
    net = MoE_BottleneckNet(ds.width,intrinsic_dim=d,n_experts=2*d)
    net.autoencoder = deepcopy(base)
    hashes = {}
    for m,path,key in ((base,folder,'base'),(net,folder/f'K{2*d}D{d}'/'MoE','model')):
        p = path/'model.pth'
        hashes[key] = sha256(p.read_bytes()).hexdigest()
        m.load_state_dict(torch.load(p,map_location='cpu',weights_only=True))
    check_backbone(base,net)
    return net.eval().requires_grad_(False).to(ds.device),hashes


def policies(net,x,t,w,scale):
    h = net.autoencoder.encode(x,t)
    delta,y = cycle(net.autoencoder,net.moe.experts,h)
    prior = net.moe.gate(h)
    scores = [prior]
    for arm in ARMS[1:]:
        scores.append(prior-temper(penalty(risk(delta,w,scale,arm)),t))
    return y,torch.stack(scores)


def readout(y,s,hard):
    if hard:
        p = torch.nn.functional.one_hot(s.argmax(-1),s.shape[-1]).to(s)
    else:
        p = s.softmax(-1)
    return (p.unsqueeze(-1)*y).sum(1),p.unsqueeze(-1)


class Router(torch.nn.Module):
    def __init__(self,net,weight,scale,arm):
        super().__init__()
        self.net = net
        self.register_buffer('weight',weight)
        self.register_buffer('scale',scale)
        self.arm = arm

    @property
    def autoencoder(self):
        return self.net.autoencoder

    def forward(self,x,t,hard=False):
        y,s = policies(self.net,x,t,self.weight,self.scale)
        return readout(y,s[ARMS.index(self.arm)],hard)


def verify(net,x,w,scale,clock):
    """Recompute scores and each expert separately at the clean and noisy times."""
    worst = 0.
    base = net.autoencoder
    for time in (.99,(.99+clock)/2):
        t = x.new_full((len(x),1),time)
        h = base.encode(t*x,t)
        y = torch.stack([base.decode(m(h)[0]) for m in net.moe.experts],1)
        dh = torch.stack([base.encode(.99*v,t.new_full(t.shape,.99))-h for v in y.unbind(1)],1)
        for arm in ARMS:
            s = net.moe.gate(h)
            if arm!='prior':
                s = s-temper(penalty(risk(dh,w,scale,arm)),t)
            router = Router(net,w,scale,arm)
            actual,prob = router(t*x,t)
            ref = (s.softmax(-1).unsqueeze(-1)*y).sum(1)
            torch.testing.assert_close(actual,ref,atol=1.e-8,rtol=1.e-8)
            torch.testing.assert_close(prob.squeeze(-1),s.softmax(-1),atol=1.e-8,rtol=1.e-8)
            worst = max(worst,float((actual-ref).abs().max()))
            if arm=='prior':
                torch.testing.assert_close(actual,net(t*x,t)[0])
    return worst


def measure(ds,net,w,scale):
    """Full test stream. Share all decodes and cycles across policies."""
    total = torch.zeros((len(ARMS),2,ds.width),device=ds.device,dtype=torch.float64)
    edits = total.new_zeros((len(ARMS),3))
    oracle,n = 0.,0
    for _,x in ds.stream(ds.test,4096):
        y,s = policies(net,.99*x,x.new_full((len(x),1),.99),w,scale)
        winner = s.argmax(-1)
        loss = (y-x[:,None]).square().mean(-1)
        oracle = oracle+loss.amin(-1).sum(dtype=torch.float64)
        selected = loss.gather(1,winner.T).T
        edits[:,0] += (winner!=winner[0]).sum(-1)
        edits[:,1] += (selected<selected[0]).sum(-1)
        edits[:,2] += (selected>selected[0]).sum(-1)
        for i,logits in enumerate(s):
            for j,hard in enumerate((False,True)):
                pred,_ = readout(y,logits,hard)
                total[i,j] += (pred-x).square().sum(0,dtype=torch.float64)
        n += len(x)
    if n!=len(ds.test) or not torch.isfinite(total).all():
        raise ValueError('Invalid or incomplete reconstruction')
    for arm,error,changed in zip(ARMS,total,edits):
        for j,mode in enumerate(('soft','hard')):
            yield dict(arm=arm,mode=mode,n=n,full=float((error[j].mean()/n).sqrt()),
                       end=float((error[j,:ds.C].mean()/n).sqrt()),oracle_hard=float((oracle/n).sqrt()),
                       changed=int(changed[0]),better=int(changed[1]),worse=int(changed[2]))


def generate(ds,net,w,scale,clock):
    n = len(ds.test)
    precision = torch.float64 if n>2**24 else torch.float32
    ranks = torch.linspace(0,n-1,SAMPLES,device=ds.device,dtype=precision).long()
    truth = ds.from_ranks(ds.test,ranks.cpu().numpy())
    target = signature(truth)
    for seed in DRAWS:
        z = torch.randn(truth.shape,generator=torch.Generator().manual_seed(seed)).to(ds.device)
        for arm in ARMS:
            model = net if arm=='prior' else Router(net,w,scale,arm)
            for hard in (False,True):
                generated,_ = sample(model,z,clock,hard)
                yield dict(arm=arm,mode='hard' if hard else 'soft',draw=seed,noise=signature(z),
                           target=target,n=len(truth),steps=100,w1=generation_distance(truth,generated))


@torch.no_grad()
def run(tag,name,archive,device='cuda'):
    ds = load_data(name,torch.device(device),archive/'data'/'timeseries')
    dest = HERE/'out'/tag/name
    dest.mkdir(parents=True,exist_ok=False)
    d,clock,_,_,_ = geometry(ds,dest)
    net,ids = checkpoint(ds,d,archive)
    ix = np.random.default_rng(451176).choice(len(ds.train),5000,replace=False)
    x = ds.from_ranks(ds.train,ix)
    w,scale,radius = fit(net,x)
    w = w.to(x)
    delta = verify(deepcopy(net).double().cpu(),x[:48].double().cpu(),w.double().cpu(),
                   scale.double().cpu(),clock)
    meta = dict(name=name,group=GROUP[name],seed=1,k=2*d,d=d,width=ds.width,clock=clock,
                n_train=len(ds.train),n_val=len(ds.val),n_test=len(ds.test),fit=len(x),
                radius=float(radius),scale=float(scale),inputs=signature(x),learned=w.numel(),
                weight=signature(w),delta=delta,**ids)
    print(meta,flush=True)
    for key,records in [('samples',generate(ds,net,w,scale,clock)),('scores',measure(ds,net,w,scale))]:
        table(dest/(key+'.csv'),[dict(**meta,**r) for r in records])
        print(name,key,'complete',flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('name',choices=GROUP)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
