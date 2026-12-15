"""Offset Klein grid for the cycle gate alone, without any coordinate update."""
import torch

from basin_eval import arguments,key,model
from echo_eval import install
from echo_probe import OUT,source,table
from echo_stress import measure


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial,device='cuda'):
    if name!='klein':
        raise ValueError('Klein grid required')
    stem = key(name,data_seed,seed,mode,trial)
    folder = OUT/tag/stem
    folder.mkdir(exist_ok=False,parents=True)
    ds = source(name,data_seed)
    net = model(OUT/'basinFit'/stem,name).double()
    install(net,ds.high.contiguous().double(),'metric')
    lift = torch.from_numpy(ds.projection_matrix.T).double().to(device)
    records = measure(net.to(device),512,lift)
    table(folder/'fine.csv',[dict(r,grid=512) for r in records])


if __name__=='__main__':
    p = arguments()
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
