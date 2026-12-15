"""Generation control with the original coordinates and updated inverse maps."""
import torch

from echo_merge import OUT,arguments,source,starting,key,digest,draw
from report import rows


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial,device='cuda'):
    if mode!='diffusion' or name not in ('lorenz','klein'):
        raise ValueError((name,mode))
    args = name,data_seed,seed,mode,trial
    stem = key(*args)
    src = OUT/'spanControl'/stem
    state = torch.load(src/'inverse.pth',map_location='cpu',weights_only=True)
    ds = source(name,data_seed)
    if (stem,'decoder',digest(ds.high.contiguous()))!=(state['stem'],state['update'],state['observations']):
        raise ValueError('Wrong intervention')
    net = starting(*args)
    for k,v in state['decoders'].items():
        net.moe.experts[k].decoder.load_state_dict(v)
    dest = OUT/tag/stem
    dest.mkdir(parents=True,exist_ok=False)
    draw(dest,ds,net,*args,'decoder',device)
    if {r['weight'] for r in rows(dest/'samples.csv')}!={state['weight']}:
        raise ValueError('Generation control and reconstruction use different gates')


if __name__=='__main__':
    p = arguments()
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
