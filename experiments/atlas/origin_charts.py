"""Frozen-encoder probes: either transfer the decoder or initialize it identically."""
import argparse
import torch

import learn
from origin_fit import digest, BottleneckNet
from pilot import OUT, SHAPES, load, prepare
from report import table


def read(tag,name,mode,seed,data_seed):
    path = OUT/tag/mode/f's{seed}'/f'{name}.pth'
    ck = torch.load(path,weights_only=True,map_location='cpu')
    meta = ck['meta']
    if (meta['name'],meta['mode'],meta['seed'],meta['data_seed'])!=(name,mode,seed,data_seed):
        raise ValueError('Mismatched Phase 1 checkpoint')
    return ck


def initialize(state,seed,reset):
    if not reset:
        return state
    torch.manual_seed(seed+50000)
    fresh = BottleneckNet(64).state_dict()
    return {k:(fresh[k] if k.startswith('decoder.') else v) for k,v in state.items()}


def probe(name,mode,seed,args):
    ck = read(args.source,name,mode,seed,args.data_seed)
    x = prepare(name,args.data_seed)[1]
    if ck['meta']['observations']!=digest(x):
        raise ValueError('Observations changed')
    for probe_name in args.probes:
        tag = f'{args.tag}/{probe_name}/{mode}/s{seed}'
        dest = OUT/tag/f'{name}.pth'
        if dest.exists():
            raise FileExistsError(dest)
        cfg = learn.arguments([tag,name,'--endpoint-only','--device',args.device,
                               '--seed',str(seed),'--factor','4','--steps',str(args.steps)])
        cfg.source = args.source
        cfg.nn = getattr(args,'nn',cfg.nn)
        cfg.pair_nn = getattr(args,'pair_nn',None)
        cfg.probe = probe_name
        cfg.mode = mode
        cfg.align = args.align
        if probe_name=='unaligned':
            cfg.align = 0.
        state = initialize(ck['model'],seed,probe_name!='transfer')
        learn.train(name,cfg,data_seed=args.data_seed,initial=state)
        net = load(name,tag)
        for key,p in net.autoencoder.state_dict().items():
            if not key.startswith('decoder.') and not torch.equal(p,state[key]):
                raise AssertionError(f'Changed encoder tensor: {key}')
        start = torch.cat([p.flatten() for k,p in state.items() if k.startswith('decoder.')])
        table(dest.with_suffix('.csv'),[dict(**ck['meta'],probe=probe_name,decoder=digest(start),
                                             updates=cfg.steps,chart_batch=cfg.batch,K=net.moe.n_experts)])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('source')
    p.add_argument('mode',choices=('clean','diffusion'))
    p.add_argument('name',choices=SHAPES)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--data-seed',type=int,default=1)
    p.add_argument('--probes',nargs='+',choices=('transfer','reset','unaligned'),
                   default=['transfer','reset'])
    p.add_argument('--steps',type=int,default=6000)
    p.add_argument('--align',type=float,default=.05)
    p.add_argument('--device',default='cuda')
    args = p.parse_args()
    torch.set_num_threads(1)
    probe(args.name,args.mode,args.seed,args)
