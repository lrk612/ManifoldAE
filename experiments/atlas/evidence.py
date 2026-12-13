"""Use an identical observation-space mixture in denoising calibration and sampling."""
import argparse
from pathlib import Path

import torch
from torch import nn

from pilot import OUT, ROOT, SHAPES, prepare, load, save_state
from core import phase2
from learn import experts
from verify import encode
from noise import NoiseEncoder, Corrected, local_time, fit
from connected_fit import inputs
from coverage_probe import checkpoint
from pde_transfer import even
from pde.evaluate import sample, generation_distance, SAMPLES as FIELD_N
from manifolds.run import EVAL_SEED, SAMPLES
from manifolds.evaluate import wasserstein_distance
from report import table


class Evidence(nn.Module):
    """Relax the re-encoding penalty according to measured sensitivity to input noise."""
    @torch.no_grad()
    def __init__(self,base,x,seed):
        super().__init__()
        self.base = base
        h = base.encode(.99*x,x.new_full((len(x),1),.99))
        width2 = (h-h.mean(0)).square().sum(1).mean()*.0125**2
        if not torch.isfinite(width2) or width2<=0:
            raise ValueError('Degenerate training features.')
        self.register_buffer('width2',width2)
        rng = torch.Generator(device=x.device).manual_seed(seed)
        point = x[torch.randint(len(x),(512,),generator=rng,device=x.device)]
        noise = torch.randn(point.shape,generator=rng,device=x.device)
        scales = []
        for time in torch.linspace(.01,.99,33,device=x.device):
            t = time.expand(len(point),1)
            clean = base.encode(t*point,t)
            den = base.encode(t*point+(1-t)*noise,t)
            scales.append((den-clean).square().sum(1).mean()/(1-time)**2)
        self.register_buffer('sensitivity',torch.stack(scales))

    def forward(self,h,t,y,g):
        # Interpolate sensitivity between training knots. Noise correction vanishes
        # at the clean encoding convention t=.99, as in the calibration adapter.
        u = ((t-.01)*(32/.98)).clamp(0.,32.)
        left = u.long().clamp_max(31)
        gain = torch.lerp(self.sensitivity[left],self.sensitivity[left+1],u-left)
        variance = self.width2+(.99-t).square()*gain
        step = t.expand_as(g).reshape(-1,1)
        back = self.base.encode(step*y.flatten(0,1),step).unflatten(0,g.shape)
        penalty = (back-h[:,None]).square().sum(2)/variance
        weight = self.width2/variance
        return ((g+.05*weight/g.shape[1]).log()-penalty).softmax(1)


class Calibrated(nn.Module):
    def __init__(self,model,adapter,routing):
        super().__init__()
        self.autoencoder = Corrected(model,adapter)
        self.moe = model.moe
        self.routing = routing

    def forward(self,x,t,hard=False):
        h = self.autoencoder.encode(x,t)
        features,_ = experts(self.moe,h)
        g = self.moe.gate(h).softmax(1)
        y = self.autoencoder.decode(features.flatten(0,1)).unflatten(0,g.shape)
        if self.routing is not None:
            g = self.routing(h,t,y,g)
        if hard:
            g = nn.functional.one_hot(g.argmax(1),g.shape[1]).to(y.dtype)
        return (y*g[...,None]).sum(1),g[...,None]


@torch.no_grad()
def check(net,x,ts):
    # Compare the full inference path with separate calls to the individual decoders.
    t = torch.linspace(ts,.99,len(x),device=x.device)[:,None]
    xt = t*x+(1-t)*torch.randn_like(x)
    h = net.autoencoder.encode(xt,t)
    g = net.moe.gate(h).softmax(1)
    y = torch.stack([net.autoencoder.decode(a(h)[0]) for a in net.moe.experts],1)
    if net.routing is not None:
        g = net.routing(h,t,y,g)
    ref = (g[...,None]*y).sum(1)
    out,weights = net(xt,t)
    torch.testing.assert_close(weights[...,0],g,atol=5e-5,rtol=5e-5)
    torch.testing.assert_close(out,ref,atol=5e-5,rtol=5e-5)
    torch.testing.assert_close(net(xt,t,True)[0],y[torch.arange(len(x),device=x.device),g.argmax(1)],
                               atol=5e-5,rtol=5e-5)
    return float((out-ref).abs().max())


def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    name = cfg.name
    if name=='ks':
        model,_,x,scale,ts,tracks = inputs(cfg)
        truth = even(even(tracks.flatten(0,1),1000),FIELD_N)
        size = FIELD_N
    else:
        ds,data,reference,ts,_ = prepare(name,1)
        model = load(name,cfg.start,cfg.device)
        if checkpoint(OUT/cfg.start/f'{name}.pth').get('adapter') is not None:
            raise ValueError('Use weights before noise calibration.')
        x,size = data.to(cfg.device),SAMPLES
    model.requires_grad_(False).eval()
    ts = local_time(model,x,ts)
    initial = torch.randn((size,x.shape[1]),generator=torch.Generator().manual_seed(EVAL_SEED)).to(x.device)
    clean = encode(model,x)
    rows = []
    for key in ('plain','evidence'):
        routing = Evidence(model.autoencoder,x,cfg.seed) if key=='evidence' else None
        torch.manual_seed(cfg.seed)
        adapter = NoiseEncoder(x.shape[1]).to(x.device)
        fit(model,adapter,x,ts,cfg,routing=routing)
        net = Calibrated(model,adapter,routing).eval().requires_grad_(False)
        if not torch.equal(encode(net,x),clean):
            raise ValueError('Calibration changed the clean encoder.')
        delta = check(net,x[:128],ts)
        state = dict(adapter=adapter.state_dict(),start=cfg.start,ts=ts,mode=key,seed=cfg.seed,
                     steps=cfg.steps,batch=cfg.batch,name=name)
        if routing is not None:
            state.update(width2=routing.width2,sensitivity=routing.sensitivity)
        save_state(dest/f'{key}.pth',state)
        row = dict(name=name,K=model.moe.n_experts,start=cfg.start,mode=key,ts=ts,max_delta=delta)
        for hard,col in [(False,'soft_w1'),(True,'hard_w1')]:
            if name=='ks':
                pred,_ = sample(net,initial,ts,hard)
                row[col] = generation_distance(truth,pred)*scale
            else:
                pred = phase2.sample(net,ds,num_samples=size,steps=100,t_speciation=ts,
                                     hard=hard,initial_noise=initial)[0]
                row[col] = wasserstein_distance(reference.numpy(),ds.project_down(pred.cpu().numpy()))
            print(key,col,row[col],flush=True)
        rows.append(row)
    table(dest/'generation.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=('ks','lorenz',*SHAPES))
    p.add_argument('tag')
    p.add_argument('start')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    p.add_argument('--steps',type=int,default=5000)
    p.add_argument('--batch',type=int,default=256)
    p.add_argument('--seed',type=int,default=1)
    p.set_defaults(sample_target=False)
    torch.set_num_threads(1)
    run(p.parse_args())
