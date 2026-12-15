"""Temper chart penalties by excess noise variance, in both fit and sampling."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import torch
import noise

from basin_fit import key,model
from basin_scan import checkpoint
from chord_draw import (SplitDenoiser,smooth,BottleneckNet,leading_std,refit,check_endpoint,
                        timed_weights,DRAWS,SAMPLES,phase2,wasserstein_distance)
from echo_gate import fit,penalty
from echo_probe import TEST,OUT,source,slug,network,arguments,table,digest


def temper(cost,t):
    # At and above .99 the correction is exactly the clean gate. Earlier, its
    # influence is bounded by the squared feature tolerance / excess variance.
    variance = (((1.-t)/t.clamp_min(1.e-6)).square()-(1./99)**2).relu()
    extra = torch.where(t>=.99,torch.zeros_like(variance),variance)
    return cost/(1.+cost*extra/.025**2)


def dispatch(chart,h,t,y,w):
    base = chart.autoencoder
    if isinstance(base,noise.Corrected):
        base = base.backbone
    p = y.flatten(0,1)
    u = base.encode(.99*p,p.new_full((len(p),1),.99)).view_as(y)
    predicted = ((u-h[:,None])@w).norm(dim=-1)
    return chart.moe.gate(h)-temper(penalty(predicted),t)


class Scheduled(SplitDenoiser):
    def __init__(self,early,late,w,alpha=1.):
        super().__init__(early,late)
        if not 0<alpha<=1:
            raise ValueError('Invalid trained gate scale')
        self.alpha = float(alpha)
        self.register_buffer('weight',w)

    def forward(self,x,t,hard=False):
        net = self.atlas
        h = net.autoencoder.encode(x,t)
        features = torch.stack([a(h)[0] for a in net.moe.experts],1)
        y = net.autoencoder.decode(features.flatten(0,1)).view_as(features)
        s = self.alpha*dispatch(net,h,t,y,self.weight)
        if hard:
            g = torch.nn.functional.one_hot(s.argmax(1),s.size(1)).to(s)
        else:
            g = timed_weights(s,t)
        return (g[:,:,None]*y).sum(1),g[:,:,None]


def calibrate(ds,start,clean,ck,w,seed,device,alpha=1.):
    early = smooth(BottleneckNet(64),18.).to(device)
    early.load_state_dict(ck['model'])
    if ck['meta']['observations']!=digest(ds.high):
        raise ValueError('Wrong Phase 1 observations')
    for k,v in early.state_dict().items():
        if not k.startswith('decoder.') and not torch.equal(v,clean.autoencoder.state_dict()[k]):
            raise ValueError('Different shared encoder')
    x = ds.high.to(device).contiguous()
    clock = noise.local_time(start,x,(1/(1+leading_std(ds.high))).item())
    late = deepcopy(clean)
    late.autoencoder = noise.Corrected(late,noise.NoiseEncoder(64).to(device))
    late.switch_time = clock
    net = Scheduled(early,late,w,alpha).eval().requires_grad_(False)
    def routing(h,t,y,g):
        return timed_weights(net.alpha*dispatch(clean,h,t,y,w),t)
    with torch.enable_grad():
        refit(net,clean,x,seed,routing=routing)
    check_endpoint(net,clean,x)
    return net


def verify(net,x):
    # Use the actual sampling dispatch and independent predictions for each expert.
    if not 0.<net.switch_time<.99:
        raise ValueError('No late denoising interval')
    worst = dict(soft_delta=0.,hard_delta=0.)
    chart = net.atlas
    for time in (.99,(.99+net.switch_time)/2,.98):
        if time<net.switch_time:
            continue
        t = x.new_full((len(x),1),time)
        h = chart.autoencoder.encode(time*x,t)
        prior = chart.moe.gate(h)
        y = torch.stack([chart.autoencoder.decode(a(h)[0]) for a in chart.moe.experts],1)
        u = torch.stack([chart.autoencoder.backbone.encode(.99*p,x.new_full((len(x),1),.99))
                         for p in y.unbind(1)],1)
        p = ((((u-h[:,None])@net.weight).norm(dim=-1)-.025).relu()/.0125).square()
        v = max(0.,((1.-time)/time)**2-(1./99)**2) if time<.99 else 0.
        s = net.alpha*(prior-p/(1.+p*(v/.025**2)))
        for kind,hard in [('soft',False),('hard',True)]:
            out,actual = phase2.sampling_prediction(net,x*t,t,net.switch_time,hard)
            g = torch.nn.functional.one_hot(s.argmax(1),s.size(1)).to(s) if hard else timed_weights(s,t)
            ref = (g[:,:,None]*y).sum(1)
            torch.testing.assert_close(actual,g,atol=1.e-9,rtol=1.e-9)
            torch.testing.assert_close(out,ref,atol=1.e-9,rtol=1.e-9)
            worst[kind+'_delta'] = max(worst[kind+'_delta'],float((out-ref).abs().max()))
    return worst


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,base,device='cuda'):
    if mode!='diffusion' or base not in ('stress','refined'):
        raise ValueError('Expected a diffusion atlas')
    dest = OUT/tag/slug(name,data_seed,seed,mode,base)
    dest.mkdir(parents=True,exist_ok=False)
    ds = source(name,data_seed)
    clean,trial = network(name,data_seed,seed,mode,base)
    draw(dest,ds,clean,name,data_seed,seed,mode,trial,base,device)


@torch.no_grad()
def draw(dest,ds,clean,name,data_seed,seed,mode,trial,base,device):
    w,_,_ = fit(clean,ds.high.contiguous().double())
    start = model(OUT/'basinFit'/key(name,data_seed,seed,mode,0),name,device,initial=True)
    net = calibrate(ds,start,clean.float().to(device),checkpoint(name,data_seed,seed,mode),
                    w.float().to(device),seed,device)
    checks = verify(deepcopy(net).cpu().double(),ds.high[:256].double())
    common = dict(name=name,data_seed=data_seed,seed=seed,base=base,trial=trial,arm='tempered',
                  n=SAMPLES,steps=100,switch=net.switch_time,parameters=sum(p.numel() for p in net.parameters()),
                  learned=w.numel(),weight=digest(w),recalibrated=1,**checks)
    jobs = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for draw in DRAWS:
            z = torch.randn((SAMPLES,64),generator=torch.Generator().manual_seed(draw))
            for policy in ('soft','hard'):
                out = phase2.sample(net,ds,initial_noise=z,num_samples=SAMPLES,steps=100,
                                    t_speciation=net.switch_time,hard=policy=='hard')[0]
                if not torch.isfinite(out).all():
                    raise FloatingPointError((name,data_seed,seed,policy))
                task = pool.submit(wasserstein_distance,ds.low.numpy(),ds.project_down(out.cpu().numpy()))
                jobs.append((dict(**common,mode=policy,draw=draw,initial=digest(z)),task))
        table(dest/'samples.csv',[dict(**meta,w1=a.result()) for meta,a in jobs])


if __name__=='__main__':
    p = arguments()
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
