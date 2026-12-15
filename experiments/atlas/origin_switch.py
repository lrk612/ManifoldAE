"""Keep the original diffusion model at high noise; share only the time schedule."""
import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from origin_charts import read
from origin_fit import digest, BottleneckNet
from pilot import OUT, SHAPES, load, prepare, smooth
from core import phase2
from manifolds.run import SAMPLES, EVAL_SEED
import generate
import noise
from report import table


class SplitDenoiser(torch.nn.Module):
    """Use the existing phase2 sampler; both branches are single neural passes."""
    def __init__(self,early,late):
        super().__init__()
        self.autoencoder = early
        self.atlas = late
        self.switch_time = late.switch_time

    def forward(self,x,t,hard=False):
        return self.atlas(x,t,hard=hard)


def assemble(early,late,name,seed):
    state = read(early,name,'diffusion',seed,1)
    backbone = smooth(BottleneckNet(64),18.)
    backbone.load_state_dict(state['model'])
    chart = load(name,f'{late}/calibrated/s{seed}')
    return SplitDenoiser(backbone,chart).eval()


def run(args):
    seed,name = args.seed,args.name
    ds,x,truth,_,_ = prepare(name,1)
    folder = OUT/args.tag/f's{seed}'
    folder.mkdir(exist_ok=True,parents=True)
    dest = folder/f'{name}.csv'
    if dest.exists():
        raise FileExistsError(dest)
    # Match adapter training across initial alignment weights. The original
    # high-noise model stays frozen in both cases.
    late_tags = dict(original=args.original,distilled=args.distilled)
    if args.aligned:
        for label in late_tags:
            source = f'{args.aligned}/{label}/transfer/diffusion/s{seed}'
            late_tags[label] = f'{args.tag}/{label}'
            target = f'{late_tags[label]}/calibrated/s{seed}'
            cfg = noise.arguments([target,source,name,'--seed',str(seed),
                                   '--device',args.device,'--local-time'])
            noise.run(name,cfg)

    def evaluate(key,route,y,meta):
        if not np.isfinite(y).all():
            raise FloatingPointError((key,route))
        return {**meta,**generate.score(key,name,route,ds,truth.numpy(),y)}

    jobs = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for label,late in late_tags.items():
            net = assemble(args.early,late,name,seed).to(args.device)
            # The .99 adapter output is exactly zero, and no separate inference
            # pass, table of samples or numerical correction enters a chart.
            anchor = x[:256].to(args.device)
            t = anchor.new_full((len(anchor),1),.99)
            with torch.no_grad():
                h = net.atlas.autoencoder.encode(.99*anchor,t)
                original = net.atlas.autoencoder.backbone.encode(.99*anchor,t)
                if not torch.equal(h,original):
                    raise ValueError('Changed endpoint')
                f,p = net.atlas.moe.expert_outputs(h)
                y = net.atlas.autoencoder.decode(f.flatten(0,1)).unflatten(0,p.shape)
                check = (y*p[:,:,None]).sum(1)
                pred,_ = phase2.sampling_prediction(net,.99*anchor,t,net.switch_time)
                delta = float((pred-check).abs().max())
                torch.testing.assert_close(pred,check)
            for draw in args.draws:
                initial = torch.randn((SAMPLES,64),generator=torch.Generator().manual_seed(draw))
                meta = dict(stage=label,seed=seed,draw=draw,initial=digest(initial),steps=100,
                            n=SAMPLES,switch=net.switch_time,soft_delta=delta,
                            parameters=sum(p.numel() for p in net.parameters()))
                for route in ('soft','hard'):
                    points = phase2.sample(net,ds,initial_noise=initial,num_samples=SAMPLES,steps=100,
                                           t_speciation=net.switch_time,hard=route=='hard')[0]
                    jobs.append(pool.submit(evaluate,label,route,points.cpu().numpy(),meta))
            net.cpu()
        table(dest,[job.result() for job in jobs])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('name',choices=SHAPES)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--early',default='originP1')
    p.add_argument('--original',default='originGen')
    p.add_argument('--distilled',default='originDGen')
    p.add_argument('--aligned',help='Train matched adapters for the two strongly aligned arms')
    p.add_argument('--draws',nargs='+',type=int,default=[EVAL_SEED,9571,9572])
    p.add_argument('--device',default='cuda')
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args)
