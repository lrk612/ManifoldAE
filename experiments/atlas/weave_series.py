"""Transfer a frozen v7 time-series atlas with its native softmax and sampler."""
import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

import echo_series as echo
from echo_gate import cycle,fit
from echo_time import temper
from pilot import OUT
from report import table
from weave_fit import cost,learn,scores


ARMS = ('metric','wide')
COUNTS = ('changed','better','worse','metric_changed','metric_better','metric_worse',
          'bad','rescued','damaged','unavailable','covered','overlap','double_ok','points')


def features(net,x,t,w):
    h = net.autoencoder.encode(x,t)
    delta,y = cycle(net.autoencoder,net.moe.experts,h)
    return y,net.moe.gate(h),(delta@w).norm(dim=-1)


def calibrate(net,x,w,radius):
    # Keep the 5,000 training scores, never all decoded CAMELSH windows.
    parts = []
    for v in x.split(512):
        y,prior,risk = features(net,.99*v,v.new_full((len(v),1),.99),w)
        parts.append((prior,risk,(y-v[:,None]).norm(dim=2)/radius))
    prior,risk,error = [torch.cat(a).cpu().double() for a in zip(*parts)]
    params = learn(x,prior,risk,error)
    result = {}
    for arm in ARMS:
        theta = params[arm]
        s = scores(prior,risk,theta)
        overlap = int(((s.amax(1,keepdim=True)-s<.5).sum(1)>1).sum())
        if not torch.isfinite(s).all():
            raise ValueError('Nonfinite calibration')
        result[arm] = dict(zip(('beta','alpha','multiplier'),theta.tolist()),train_overlap=overlap)
    return {p:params[p].to(x) for p in ARMS},result


def dispatch(prior,risk,t,theta):
    # Temper the complete penalty once. No Lorenz adapter or temporal temperature.
    return theta[2]*(prior-temper(cost(risk,theta),t))


class Router(torch.nn.Module):
    def __init__(self,net,w,theta):
        super().__init__()
        self.net = net
        self.register_buffer('weight',w)
        self.register_buffer('theta',theta)

    @property
    def autoencoder(self):
        return self.net.autoencoder

    def forward(self,x,t,hard=False):
        y,prior,risk = features(self.net,x,t,self.weight)
        return echo.readout(y,dispatch(prior,risk,t,self.theta),hard)


def verify(net,x,w,scale,params,clock):
    """Check both sampling times, each decoder and the original metric implementation."""
    worst = 0.
    base = net.autoencoder
    metric = echo.Router(net,w,scale,'metric')
    for time in (.99,(.99+clock)/2):
        t = x.new_full((len(x),1),time)
        h = base.encode(t*x,t)
        y = torch.stack([base.decode(m(h)[0]) for m in net.moe.experts],1)
        dh = torch.stack([base.encode(.99*z,t.new_full(t.shape,.99))-h for z in y.unbind(1)],1)
        risk = (dh@w).norm(dim=-1)
        prior = net.moe.gate(h)
        for arm,theta in params.items():
            router = Router(net,w,theta)
            s = scores(prior,risk,theta) if time==.99 else dispatch(prior,risk,t,theta)
            for hard in (False,True):
                pred,g = router(t*x,t,hard)
                ref,prob = echo.readout(y,s,hard)
                if arm=='metric':
                    old,old_g = metric(t*x,t,hard)
                    torch.testing.assert_close(pred,old,atol=0,rtol=0)
                    torch.testing.assert_close(g,old_g,atol=0,rtol=0)
                torch.testing.assert_close(g,prob,atol=1.e-8,rtol=1.e-8)
                torch.testing.assert_close(pred,ref,atol=1.e-8,rtol=1.e-8)
                worst = max(worst,float((pred-ref).abs().max()))
    return worst


def counts(s,winner,selected,good):
    """Keep the original comparisons against prior, then pair changes against metric."""
    band = s.amax(2,keepdim=True)-s<.5
    eligible = (band & good).sum(2)
    bad = ~good.gather(1,winner[1:].T).T
    values = []
    for i in (0,1):
        values.extend([(winner[1:]!=winner[i]).sum(1),(selected[1:]<selected[i]).sum(1),
                       (selected[1:]>selected[i]).sum(1)])
    return torch.stack(values+[bad.sum(1),(bad[0]&~bad).sum(1),(~bad[0]&bad).sum(1),
                       (~good.any(1)).sum().expand(len(ARMS)),(eligible>0).sum(1),
                       (band.sum(2)>1).sum(1),(eligible>1).sum(1),band.sum((1,2))],1)


def measure(ds,net,w,radius,params):
    total = torch.zeros((len(ARMS),2,ds.width),device=ds.device,dtype=torch.float64)
    edits = total.new_zeros((len(ARMS),len(COUNTS)),dtype=torch.long)
    oracle,n = 0.,0
    for _,x in ds.stream(ds.test,4096):
        t = x.new_full((len(x),1),.99)
        y,prior,risk = features(net,.99*x,t,w)
        s = torch.stack([dispatch(prior,risk,t,params[p]) for p in ARMS])
        winner = torch.cat((prior.argmax(1)[None],s.argmax(-1)))
        error = y-x[:,None]
        loss = error.square().mean(-1)
        oracle = oracle+loss.amin(-1).sum(dtype=torch.float64)
        selected = loss.gather(1,winner.T).T
        edits += counts(s,winner,selected,error.norm(dim=2)/radius<=.05)
        for i,logits in enumerate(s):
            for j,hard in enumerate((False,True)):
                pred,_ = echo.readout(y,logits,hard)
                total[i,j] += (pred-x).square().sum(0,dtype=torch.float64)
        n += len(x)
    if n!=len(ds.test) or not n or not torch.isfinite(total).all() or not torch.isfinite(oracle):
        raise ValueError('Invalid or incomplete reconstruction')
    for arm,error,v in zip(ARMS,total,edits.tolist()):
        for j,mode in enumerate(('soft','hard')):
            yield dict(arm=arm,mode=mode,n=n,full=float((error[j].mean()/n).sqrt()),
                       end=float((error[j,:ds.C].mean()/n).sqrt()),oracle_hard=float((oracle/n).sqrt()),
                       **dict(zip(COUNTS,v)))


def generate(ds,net,w,params,clock):
    n = len(ds.test)
    precision = torch.float64 if n>2**24 else torch.float32
    ranks = torch.linspace(0,n-1,echo.SAMPLES,device=ds.device,dtype=precision).long()
    truth = ds.from_ranks(ds.test,ranks.cpu().numpy())
    target = echo.signature(truth)
    for seed in echo.DRAWS:
        z = torch.randn(truth.shape,generator=torch.Generator().manual_seed(seed)).to(ds.device)
        for arm in ARMS:
            model = Router(net,w,params[arm])
            for hard in (False,True):
                generated,_ = echo.sample(model,z,clock,hard)
                yield dict(arm=arm,mode='hard' if hard else 'soft',draw=seed,noise=echo.signature(z),
                           target=target,n=len(truth),steps=100,w1=echo.generation_distance(truth,generated))


@torch.no_grad()
def run(tag,name,archive,device='cuda'):
    dest = OUT/tag/name
    if (name not in echo.GROUP or Path(tag).name!=tag or tag in ('','..') or
            dest.resolve().is_relative_to(archive.resolve())):
        raise ValueError('Expected a new output outside the source archive')
    dest.mkdir(parents=True,exist_ok=False)
    ds = echo.load_data(name,torch.device(device),archive/'data'/'timeseries')
    d,clock,_,_,_ = echo.geometry(ds,dest)
    net,ids = echo.checkpoint(ds,d,archive)
    ix = np.random.default_rng(451176).choice(len(ds.train),5000,replace=False)
    x = ds.from_ranks(ds.train,ix)
    w,scale,radius = fit(net,x)
    w = w.to(x)
    params,coefficients = calibrate(net,x,w,radius)
    delta = verify(deepcopy(net).double().cpu(),x[:48].double().cpu(),w.double().cpu(),
                   scale.double().cpu(),{a:t.double().cpu() for a,t in params.items()},clock)
    meta = dict(name=name,group=echo.GROUP[name],seed=1,k=2*d,d=d,width=ds.width,clock=clock,
                n_train=len(ds.train),n_val=len(ds.val),n_test=len(ds.test),fit=len(x),
                radius=float(radius),scale=float(scale),inputs=echo.signature(x),learned=w.numel(),
                weight=echo.signature(w),delta=delta,**ids)
    print(meta,coefficients,flush=True)
    for key,records in [('samples',generate(ds,net,w,params,clock)),('scores',measure(ds,net,w,radius,params))]:
        table(dest/(key+'.csv'),[dict(**meta,**r,**coefficients[r['arm']]) for r in records])
        print(name,key,'complete',flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('name',choices=echo.GROUP)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
