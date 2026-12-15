"""Trace the two successive learned splits back to the selected K8 cover."""
import torch

from basin_eval import (arguments,key,model,checkpoint,source,OUT,rows,table,
                        calibrated,sample_rows,replay,reconstruction,heldout,
                        TEST,EVAL,audit,partition)
from basin_refine import refined


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial,root='basinRefine',generate=False,device='cuda'):
    if name!='lorenz' or (generate and mode!='diffusion'):
        raise ValueError('Expected a Lorenz model, with diffusion for generation')
    stem = key(name,data_seed,seed,mode,trial)
    folder = OUT/tag/stem
    path = OUT/root/stem
    parent = OUT/'basinFit'/stem
    record, = rows(parent/'training.csv')
    if 'stress' not in record['arms'].split('_'):
        raise ValueError('Expected the minimum-stress parent')
    ds = source(name,data_seed)
    net = refined(path,name,device if generate else 'cpu')
    folder.mkdir(exist_ok=False,parents=True)
    if generate:
        base = OUT/'basinFit'/key(name,data_seed,seed,mode,0)
        start = model(base,name,device,initial=True)
        draw = calibrated(ds,checkpoint(name,data_seed,seed,mode),start,net,data_seed,seed,device,timed=True)
        table(folder/'samples.csv',sample_rows(ds,draw,data_seed,seed,'refined',device,timed=True))
        return
    net.double()
    x = heldout(ds,EVAL).flatten(0,1).double()
    radius = float((ds.high-ds.high.mean(0)).square().sum(1).mean().sqrt())
    table(folder/'reconstruction.csv',reconstruction(net,x,radius))
    table(folder/'replay.csv',replay(net,ds,heldout(ds,TEST),data_seed,seed,mode,'refined'))
    # Expose the original ancestor indices for accounting only. Neither inputs
    # nor routing logits are modified by this wrapper.
    ck = torch.load(path/'final.pth',map_location='cpu',weights_only=True)
    net.moe.gate = torch.nn.Sequential(net.moe.gate)
    net.moe.gate.parents = torch.as_tensor(ck['parents'],dtype=torch.long)
    pair = [('stress',model(parent,name).double()),('refined',net)]
    audit(folder,seed,pair,ds,ds.high,EVAL,partition,baseline='stress')


if __name__=='__main__':
    p = arguments()
    p.add_argument('--root',default='basinRefine')
    p.add_argument('--generate',action='store_true')
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
