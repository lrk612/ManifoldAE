"""Evaluate the diffusion arm before and after noisy calibration against v7."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from origin_charts import read
from origin_fit import digest, BottleneckNet
from pilot import OUT, SHAPES, SYSTEMS, load, prepare, smooth, MoE_BottleneckNet
from core import phase1, phase2
from manifolds.run import EVAL_SEED, SAMPLES
import generate
import noise
from report import table
import score


def reference(name,root):
    d = SYSTEMS[name][0]
    net = MoE_BottleneckNet(64,intrinsic_dim=d,n_experts=2*d)
    state = torch.load(root/name/'x64_z64/seed1/MoE/model.pth',weights_only=True,map_location='cpu')
    net.load_state_dict(state)
    return net.eval()


def run(name,args):
    seed = args.seed
    ds,x,truth,ts,_ = prepare(name,1)
    folder = OUT/args.tag/f's{seed}'
    folder.mkdir(exist_ok=True,parents=True)
    dest = folder/f'{name}.csv'
    if dest.exists():
        raise FileExistsError(dest)
    models = {}
    if args.v7:
        if seed!=1:
            raise ValueError('The reference weights are seed 1.')
        ref = reference(name,args.v7)
        table(folder/f'{name}_reconstruction.csv',[dict(name=name,**score.scan(ref.double(),name))])
        models['v7'] = ref.float()
    else:
        tag = f'{args.charts}/transfer/diffusion/s{seed}'
        target = f'{args.tag}/calibrated/s{seed}'
        ck = read(args.source,name,'diffusion',seed,1)
        if ck['meta']['observations']!=digest(x):
            raise ValueError('Training pool differs')
        cfg = noise.arguments([target,tag,name,'--seed',str(seed),'--device',args.device,'--local-time'])
        noise.run(name,cfg)
        raw = load(name,tag)
        calibrated = load(name,target)
        global_ae = smooth(BottleneckNet(64),18.)
        global_ae.load_state_dict(ck['model'])
        for k,v in global_ae.state_dict().items():
            if not k.startswith('decoder.') and not torch.equal(v,raw.autoencoder.state_dict()[k]):
                raise ValueError(k)
        # The same switch for both models isolates the adapter.
        raw.switch_time = calibrated.switch_time
        models = dict(phase1=global_ae,raw=raw,calibrated=calibrated)

    def evaluate(key,route,samples,meta):
        if not np.isfinite(samples).all():
            raise FloatingPointError((key,route))
        return {**meta,**generate.score(key,name,route,ds,truth.numpy(),samples)}

    jobs = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for key,net in models.items():
            net.to(args.device).eval()
            routes = ['global'] if key=='phase1' else ['soft','hard']
            switch = None if key=='phase1' else getattr(net,'switch_time',ts)
            for draw in args.draws:
                initial = torch.randn((SAMPLES,64),generator=torch.Generator().manual_seed(draw))
                meta = dict(model=key,seed=seed,draw=draw,initial=digest(initial),
                            steps=100,n=SAMPLES,switch=switch)
                for route in routes:
                    if route=='global':
                        y = phase1.sample(net,ds,z_inv=initial,num_samples=SAMPLES,steps=100)[0]
                    else:
                        y = phase2.sample(net,ds,initial_noise=initial,num_samples=SAMPLES,steps=100,
                                          t_speciation=switch,hard=route=='hard')[0]
                    jobs.append(pool.submit(evaluate,key,route,y.cpu().numpy(),meta))
            net.cpu()
        table(dest,[job.result() for job in jobs])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('source')
    p.add_argument('charts')
    p.add_argument('name',choices=SHAPES)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--v7',type=Path,help='Read the reference from this log root instead')
    p.add_argument('--draws',nargs='+',type=int,default=[EVAL_SEED,9571,9572])
    p.add_argument('--device',default='cuda')
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.name,args)
