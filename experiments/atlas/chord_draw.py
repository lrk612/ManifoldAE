"""Paired Lorenz generation after calibrating each chart on its own training data."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import torch

from ability_sample import verify_soft
from join_sample import check_endpoint,refit,verify_hard
from origin_fit import digest
from origin_report import DRAWS
from origin_switch import SplitDenoiser
from pilot import OUT,smooth
from core import phase2
from core.model import BottleneckNet
from manifolds.evaluate import wasserstein_distance
from manifolds.run import SAMPLES,leading_std
from report import table
import noise


def timed_weights(s,t):
    # Relative SNR of x_t = t*x + (1-t)*eps, normalized at the clean endpoint.
    gain = (t/(99*(1-t).clamp_min(1.e-6))).square()
    gain = torch.where(t>=.99,torch.ones_like(gain),gain)
    gap = (s[:,None,:]-s[:,:,None]).relu()
    return (s-16*gain*gap.square().sum(2)).softmax(1)


class TimedDenoiser(SplitDenoiser):
    def forward(self,x,t,hard=False):
        if hard:
            # The ordering is unchanged for every t.
            return self.atlas(x,t,hard=True)
        from core.model import decode_soft
        chart = self.atlas
        h = chart.autoencoder.encode(x,t)
        f,_ = chart.moe.expert_outputs(h)
        g = timed_weights(chart.moe.gate(h),t)
        return decode_soft(chart.autoencoder.decode,f,g),g.unsqueeze(-1)


def verify_timed(net,x):
    delta = 0.
    for time in (.99,(.99+net.switch_time)/2):
        t = x.new_full((len(x),1),time)
        h = net.atlas.autoencoder.encode(time*x,t)
        f,_ = net.atlas.moe.expert_outputs(h)
        y = net.atlas.autoencoder.decode(f.flatten(0,1)).unflatten(0,f.shape[:2])
        g = timed_weights(net.atlas.moe.gate(h),t)
        pred,actual = phase2.sampling_prediction(net,time*x,t,net.switch_time)
        torch.testing.assert_close(actual,g)
        ref = (y*g[:,:,None]).sum(1)
        torch.testing.assert_close(pred,ref)
        delta = max(delta,float((pred-ref).abs().max()))
    return delta


def calibrated(ds,ck,start,clean,data_seed,seed,device,timed=False):
    meta = ck['meta']
    if ((meta['data_seed'],meta['seed'],meta['mode'])!=(data_seed,seed,'diffusion')
            or meta['observations']!=digest(ds.high)):
        raise ValueError('Phase 1 and Lorenz observations do not match')
    early = smooth(BottleneckNet(64),18.)
    early.load_state_dict(ck['model'])
    early.to(device)
    clean.eval().requires_grad_(False)
    for chart in (start,clean):
        for k,v in early.state_dict().items():
            if not k.startswith('decoder.') and not torch.equal(v,chart.autoencoder.state_dict()[k]):
                raise ValueError(f'Changed shared encoder: {k}')

    # Use the original, pre-gate clock for every arm of the same training run.
    x = ds.high.to(device).contiguous()
    ts = (1/(1+leading_std(ds.high))).item()
    clock = noise.local_time(start,x,ts)
    late = deepcopy(clean)
    late.autoencoder = noise.Corrected(late,noise.NoiseEncoder(64).to(device))
    late.switch_time = clock
    net = (TimedDenoiser if timed else SplitDenoiser)(early,late).eval().requires_grad_(False)
    with torch.enable_grad():
        if timed:
            def routing(h,t,y,g):
                return timed_weights(clean.moe.gate(h),t)
            refit(net,clean,x,seed,routing=routing)
        else:
            refit(net,clean,x,seed)
    check_endpoint(net,clean,x)
    return net


@torch.no_grad()
def run(tag,root,data_seed,seed,arm,device):
    from chord_base import dataset,global_ck,initial
    from chord_train import model
    dest = OUT/tag/f'{data_seed}_{seed}_{arm}_samples.csv'
    if dest.exists():
        raise FileExistsError(dest)
    ds = dataset(data_seed)
    key = (root,data_seed,seed,'diffusion')
    if arm in ('linear','quadratic'):
        from chord_soft import WeightedGate
        clean = model(*key,'quarter',device)
        clean.moe.gate = WeightedGate(clean.moe.gate,arm)
    else:
        clean = model(*key,'quarter' if arm=='timed' else arm,device)
    net = calibrated(ds,global_ck(*key),initial(*key,device),clean,data_seed,seed,device,arm=='timed')
    rows = sample_rows(ds,net,data_seed,seed,arm,device,timed=arm=='timed')
    dest.parent.mkdir(parents=True,exist_ok=True)
    table(dest,rows)


@torch.no_grad()
def sample_rows(ds,net,data_seed,seed,arm,device,*,timed):
    """Verify dispatch and score the same three paired draws for a calibrated net."""
    x = ds.high[:256].to(device)
    check = verify_timed if timed else verify_soft
    common = dict(name='lorenz',data_seed=data_seed,seed=seed,arm=arm,n=SAMPLES,steps=100,
                  switch=net.switch_time,parameters=sum(p.numel() for p in net.parameters()),
                  recalibrated=1,soft_delta=check(net,x),hard_delta=verify_hard(net,x))
    jobs = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for draw in DRAWS:
            # CPU generators keep the initial noise identical across devices and projections.
            z = torch.randn((SAMPLES,64),generator=torch.Generator().manual_seed(draw))
            for mode in ('soft','hard'):
                out = phase2.sample(net,ds,initial_noise=z,num_samples=SAMPLES,steps=100,
                                    t_speciation=net.switch_time,hard=mode=='hard')[0]
                if not torch.isfinite(out).all():
                    raise FloatingPointError((data_seed,seed,arm,draw,mode))
                score = pool.submit(wasserstein_distance,ds.low.numpy(),ds.project_down(out.cpu().numpy()))
                jobs.append((dict(**common,draw=draw,mode=mode,initial=digest(z)),score))
        return [dict(**meta,w1=score.result()) for meta,score in jobs]


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('root')
    p.add_argument('--data-seed',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--arm',required=True)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
