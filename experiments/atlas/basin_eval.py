"""Evaluate frozen neural charts. Training references are not used at inference."""
import torch

from basin_fit import arguments,key,model
from basin_replay import replay,TEST
from basin_scan import source,checkpoint
from chord_draw import calibrated,sample_rows
from chord_seams import partition
from flow_test import heldout
from island_draw import reconstruction,TEST as EVAL
from island_surface_draw import points,reconstruction as analytic
from origin_fit import digest
from pilot import OUT
from report import rows,table
from sector_split_eval import audit


def shape(net,name,folder,n=192):
    from origin_geometry import geometry
    from topology import evaluate

    stats = geometry(net,name,1,n)
    mesh = evaluate(net,name,n*n if name=='circle' else n,.5,1)
    charts = [dict(domain=domain,**r) for domain,m in [('A',mesh),('U',mesh['U'])]
              for r in m['by_expert']]
    x = points(name,'scan',256**2 if name=='circle' else 256)
    rec = [dict(n=len(x),observations=digest(x),**r) for r in analytic(net,x)]
    if abs(rec[0]['hard']-stats['hard'])>1.e-7:
        raise ValueError('Different reconstruction grids')
    table(folder/'geometry.csv',[stats])
    table(folder/'charts.csv',charts)
    table(folder/'reconstruction.csv',rec)


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial,root='basinFit',generate=False,device='cuda',edges=False):
    group = key(name,data_seed,seed,mode,trial)
    folder = OUT/tag/group
    parent = OUT/root/group
    record, = rows(parent/'training.csv')
    ds = source(name,data_seed)
    if record['observations']!=digest(ds.high):
        raise ValueError('Changed data')
    folder.mkdir(exist_ok=False,parents=True)
    net = model(parent,name,device if generate else 'cpu')
    if edges:
        from ability_surface import measure
        if generate or name=='lorenz':
            raise ValueError('Expected a fixed analytic network')
        stats,domains = measure(net,name,data_seed)
        table(folder/'coarse.csv',[stats])
        table(folder/'domains.csv',domains)
        return
    if generate:
        if mode!='diffusion' or int(record['reset']):
            raise ValueError('Expected a transferred diffusion model')
        # The original partition sets the same clock for every selector.
        start = model(OUT/root/key(name,data_seed,seed,mode,0),name,device,initial=True)
        ck = checkpoint(name,data_seed,seed,mode)
        draw = calibrated(ds,ck,start,net,data_seed,seed,device,timed=True)
        samples = sample_rows(ds,draw,data_seed,seed,record['arms'],device,timed=True)
        table(folder/'samples.csv',[dict(r,name=name,policy='timed') for r in samples])
        return
    net.double()
    if name!='lorenz':
        shape(net,name,folder)
        return
    arm = record['arms']
    x = heldout(ds,EVAL).flatten(0,1).double()
    radius = float((ds.high-ds.high.mean(0)).square().sum(1).mean().sqrt())
    table(folder/'reconstruction.csv',reconstruction(net,x,radius))
    witnesses = replay(net,ds,heldout(ds,TEST),data_seed,seed,mode,arm)
    table(folder/'replay.csv',witnesses)
    # Different gates have no chart-to-chart lineage. Audit each independently.
    audit(folder,seed,[(arm,net)],ds,ds.high,EVAL,partition,baseline=arm)


if __name__=='__main__':
    p = arguments()
    p.add_argument('--root',default='basinFit')
    p.add_argument('--generate',action='store_true')
    p.add_argument('--edges',action='store_true')
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
