"""Pair inverse-map updates with the archived generation and seam evaluations."""
from copy import deepcopy

import torch

from ability_surface import measure
from echo_eval import install
from echo_merge import OUT,arguments,source,starting,load,key,digest,draw
from report import rows,table


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial,arm,device='cuda'):
    if name!='klein' or mode!='diffusion':
        raise ValueError('Expected a Klein diffusion atlas')
    args = name,data_seed,seed,mode,trial
    stem = key(*args)
    ds = source(name,data_seed)
    path = OUT/'spanHead'/stem
    base = load(path,starting(*args))
    x = ds.high.contiguous()
    if arm!='head':
        path = OUT/'spanInverse'/(stem+'_'+arm)
        state = torch.load(path/'inverse.pth',map_location='cpu',weights_only=True)
        if (state['stem'],state['update'],state['observations'])!=(stem,arm,digest(x)):
            raise ValueError('Wrong inverse checkpoint')
        for k,sd in state['decoders'].items():
            base.moe.experts[k].decoder.load_state_dict(sd)
    net = deepcopy(base)
    meta = install(net,x.double(),'metric')
    if {v['weight'] for v in rows(path/'summary.csv')}!={meta['weight']}:
        raise ValueError('Wrong metric')
    folder = OUT/tag/(stem+'_'+arm)
    folder.mkdir(parents=True,exist_ok=False)
    score,regions = measure(net,name,data_seed)
    table(folder/'coarse.csv',[score])
    table(folder/'domains.csv',regions)
    draw(folder,ds,base,*args,arm,device)
    if {v['weight'] for v in rows(folder/'samples.csv')}!={meta['weight']}:
        raise ValueError('Sampler did not use the same routing parameters')


if __name__=='__main__':
    p = arguments()
    p.add_argument('arm',choices=['head','anchor','patch'])
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
