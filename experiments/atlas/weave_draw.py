"""Paired WEAVE sampling. Calibrate the late noise adapter for each frozen policy."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import torch
import noise

from basin_fit import arguments,key,model
from basin_scan import checkpoint
from chord_draw import (BottleneckNet,DRAWS,SAMPLES,SplitDenoiser,check_endpoint,
                        leading_std,phase2,refit,smooth,timed_weights,wasserstein_distance)
from echo_time import OUT,digest,table,temper
from weave_fit import POLICIES,cost,prepare,scores


def dispatch(chart,h,t,y,w,theta):
    # Penalize an entire cycle once. Only the final score gets the learned gain.
    base = chart.autoencoder
    if isinstance(base,noise.Corrected):
        base = base.backbone
    p = y.flatten(0,1)
    u = base.encode(.99*p,p.new_full((len(p),1),.99)).view_as(y)
    risk = ((u-h[:,None])@w).norm(dim=-1)
    return theta[2]*(chart.moe.gate(h)-temper(cost(risk,theta),t))


class Scheduled(SplitDenoiser):
    def __init__(self,early,late,w,theta):
        super().__init__(early,late)
        if (theta.shape!=(3,) or not torch.isfinite(theta).all() or
                (theta[:2]<0).any() or theta[2]<=0):
            raise ValueError('Invalid WEAVE parameters')
        self.register_buffer('weight',w)
        self.register_buffer('theta',theta)

    def forward(self,x,t,hard=False):
        chart = self.atlas
        h = chart.autoencoder.encode(x,t)
        f = torch.stack([a(h)[0] for a in chart.moe.experts],1)
        y = chart.autoencoder.decode(f.flatten(0,1)).view_as(f)
        s = dispatch(chart,h,t,y,self.weight,self.theta)
        g = torch.nn.functional.one_hot(s.argmax(1),s.size(1)).to(s) if hard else timed_weights(s,t)
        return (g[:,:,None]*y).sum(1),g[:,:,None]


def calibrate(ds,start,clean,ck,w,theta,seed,device):
    early = smooth(BottleneckNet(64),18.).to(device)
    early.load_state_dict(ck['model'])
    if ck['meta']['observations']!=digest(ds.high):
        raise ValueError('Wrong Phase 1 observations')
    clean.eval().requires_grad_(False)
    for k,v in early.state_dict().items():
        if not k.startswith('decoder.') and not torch.equal(v,clean.autoencoder.state_dict()[k]):
            raise ValueError('Different shared encoder')
    x = ds.high.to(device).contiguous()
    clock = noise.local_time(start,x,(1/(1+leading_std(ds.high))).item())
    late = deepcopy(clean)
    late.autoencoder = noise.Corrected(late,noise.NoiseEncoder(64).to(device))
    late.switch_time = clock
    net = Scheduled(early,late,w,theta).eval().requires_grad_(False)
    def routing(h,t,y,g):
        return timed_weights(dispatch(clean,h,t,y,w,theta),t)
    with torch.enable_grad():
        refit(net,clean,x,seed,routing=routing)
    check_endpoint(net,clean,x)
    return net


@torch.no_grad()
def verify(net,x):
    """Reconstruct every expert separately, including the clean cycle and gate."""
    if not 0.<net.switch_time<.99:
        raise ValueError('No late denoising interval')
    chart = net.atlas
    beta,alpha,gain = net.theta
    worst = dict(soft_delta=0.,hard_delta=0.)
    for time in (.99,(.99+net.switch_time)/2,.98):
        if time<net.switch_time:
            continue
        t = x.new_full((len(x),1),time)
        h = chart.autoencoder.encode(t*x,t)
        prior = chart.moe.gate(h)
        y = torch.stack([chart.autoencoder.decode(a(h)[0]) for a in chart.moe.experts],1)
        u = torch.stack([chart.autoencoder.backbone.encode(.99*p,torch.full_like(t,.99))
                         for p in y.unbind(1)],1)
        risk = ((u-h[:,None])@net.weight).norm(dim=-1)
        c = beta*((risk-.025).relu()/.0125).square()+alpha*4*risk.square()/(risk.square()+.05**2)
        variance = max(0.,((1.-time)/time)**2-(1./99)**2) if time<.99 else 0.
        s = gain*(prior-c/(1.+c*(variance/.025**2)))
        if time==.99:
            torch.testing.assert_close(s,scores(prior,risk,net.theta),rtol=1.e-10,atol=1.e-10)
        snr = (time/(99*(1.-time)))**2 if time<.99 else 1.
        gap = (s[:,None,:]-s[:,:,None]).relu()
        soft = (s-16*snr*gap.square().sum(2)).softmax(1)
        hard = torch.nn.functional.one_hot(s.argmax(1),s.size(1)).to(s)
        for kind,g in [('soft',soft),('hard',hard)]:
            out,actual = phase2.sampling_prediction(net,t*x,t,net.switch_time,kind=='hard')
            ref = (g[:,:,None]*y).sum(1)
            torch.testing.assert_close(actual,g,atol=1.e-9,rtol=1.e-9)
            torch.testing.assert_close(out,ref,atol=1.e-9,rtol=1.e-9)
            worst[kind+'_delta'] = max(worst[kind+'_delta'],float((out-ref).abs().max()))
    return worst


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial,policy,device='cuda'):
    if mode!='diffusion' or policy not in POLICIES:
        raise ValueError('Expected a diffusion sampler and a known WEAVE policy')
    args = name,data_seed,seed,mode,trial
    group = key(*args)
    dest = OUT/tag/(group+'_'+policy)
    dest.mkdir(parents=True,exist_ok=False)
    ds,clean,w,_,_,params = prepare(args)
    theta = params[policy]
    start = model(OUT/'basinFit'/key(name,data_seed,seed,mode,0),name,device,initial=True)
    ck = checkpoint(name,data_seed,seed,mode)
    net = calibrate(ds,start,clean.float().to(device),ck,w.float().to(device),
                    theta.float().to(device),seed,device)
    checks = verify(deepcopy(net).cpu().double(),ds.high[:256].double())
    common = dict(name=name,stem=group,data_seed=data_seed,seed=seed,phase=mode,trial=trial,
                  base=policy,arm='tempered',policy=policy,k=len(clean.moe.experts),
                  observations=digest(ds.high),weight=digest(w),theta=digest(theta),
                  beta=float(theta[0]),alpha=float(theta[1]),multiplier=float(theta[2]),
                  n=SAMPLES,steps=100,switch=net.switch_time,parameters=sum(p.numel() for p in net.parameters()),
                  learned=w.numel(),recalibrated=1,**checks)
    tasks = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for draw in DRAWS:
            z = torch.randn((SAMPLES,64),generator=torch.Generator().manual_seed(draw))
            for kind in ('soft','hard'):
                out = phase2.sample(net,ds,initial_noise=z,num_samples=SAMPLES,steps=100,
                                    t_speciation=net.switch_time,hard=kind=='hard')[0]
                if not torch.isfinite(out).all():
                    raise FloatingPointError((group,policy,draw,kind))
                task = pool.submit(wasserstein_distance,ds.low.numpy(),ds.project_down(out.cpu().numpy()))
                tasks.append((dict(**common,mode=kind,draw=draw,initial=digest(z)),task))
        table(dest/'samples.csv',[dict(**meta,w1=task.result()) for meta,task in tasks])


if __name__=='__main__':
    p = arguments()
    p.add_argument('policy',choices=POLICIES)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
