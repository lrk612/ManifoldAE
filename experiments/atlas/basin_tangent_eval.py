"""Compare an intrachart tangent penalty with the identical gate and updates."""
import torch

from basin_eval import (arguments,key,model,checkpoint,source,OUT,rows,table,
                        calibrated,sample_rows,reconstruction,heldout,shape,
                        EVAL,audit,partition)
from basin_tangent import trained
from basin_normal import measure
from origin_witness import evaluate
from origin_fit import digest


def recheck(net,base,folder,name,data_seed,seed,mode,trial,arm_label='tangent'):
    from basin_fold import scan
    from topology import ManifoldDataset
    import numpy as np

    def search(net):
        return scan(net,name,data_seed,seed,mode,trial,192)
    before = search(base)
    after = search(net)
    table(folder/'fold.csv',[dict(arm=a,**r) for a,group in
                              [('source',before),(arm_label,after)] for r in group])
    lift = torch.from_numpy(ManifoldDataset(name,high_dim=64,seed=data_seed).projection_matrix).T.double()
    cases = []
    for r in before:
        if not r['collision']:
            continue
        pair = np.array([[r['u0'],r['v0']],[r['u1'],r['v1']]])
        for arm,chart in [('source',base),(arm_label,net)]:
            x,z,m,y = evaluate(chart,pair,lift,name,r['expert'])
            if not np.allclose(m,[r['margin0'],r['margin1']],rtol=0,atol=1.e-10):
                raise ValueError('Handoff changed')
            cases.append(dict(arm=arm,expert=r['expert'],margin0=m[0],margin1=m[1],
                              dx=np.linalg.norm(x[0]-x[1]),dz=np.linalg.norm(z[0]-z[1]),
                              dy=np.linalg.norm(y[0]-y[1]),err0=np.linalg.norm(y[0]-x[0]),
                              err1=np.linalg.norm(y[1]-x[1])))
    if cases:
        table(folder/'cases.csv',cases)


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial,generate=False,device='cuda',root='basinTangent'):
    stem = key(name,data_seed,seed,mode,trial)
    dest = OUT/tag/stem
    ds = source(name,data_seed)
    parent = OUT/root/stem
    meta, = rows(parent/'training.csv')
    if meta['observations']!=digest(ds.high):
        raise ValueError('Training data changed')
    net = trained(parent,name,device if generate else 'cpu')
    dest.mkdir(exist_ok=False,parents=True)
    if generate:
        if mode!='diffusion':
            raise ValueError(mode)
        start = model(OUT/'basinFit'/key(name,data_seed,seed,mode,0),name,device,initial=True)
        draw = calibrated(ds,checkpoint(name,data_seed,seed,mode),start,net,data_seed,seed,device,timed=True)
        batch = sample_rows(ds,draw,data_seed,seed,meta['arms'],device,timed=True)
        table(dest/'samples.csv',[dict(r,name=name) for r in batch])
        return
    base = model(OUT/'basinFit'/stem,name).double()
    net.double()
    for a,b in [(base.moe.gate,net.moe.gate),(base.autoencoder.encoder,net.autoencoder.encoder)]:
        torch.testing.assert_close(a.state_dict(),b.state_dict(),rtol=0,atol=0)
    if name=='lorenz':
        x = heldout(ds,EVAL).flatten(0,1).double()
        radius = float((ds.high-ds.high.mean(0)).square().sum(1).mean().sqrt())
        table(dest/'reconstruction.csv',reconstruction(net,x,radius))
        pair = [('source',base),('tangent',net)]
        audit(dest,seed,pair,ds,ds.high,EVAL,partition,baseline='source')
        return
    shape(net,name,dest)
    table(dest/'normal.csv',[measure(net,name)])
    from ability_surface import measure as domains
    coarse,edges = domains(net,name,data_seed)
    table(dest/'coarse.csv',[coarse])
    table(dest/'domains.csv',edges)


if __name__=='__main__':
    p = arguments()
    p.add_argument('--root',default='basinTangent')
    p.add_argument('--generate',action='store_true')
    p.add_argument('--fold',action='store_true')
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    args = vars(p.parse_args())
    if args.pop('fold'):
        tag = args.pop('tag')
        root = args.pop('root')
        del args['generate'],args['device']
        stem = key(**args)
        folder = OUT/tag/stem
        folder.mkdir(exist_ok=False,parents=True)
        base = model(OUT/'basinFit'/stem,args['name']).double()
        net = trained(OUT/root/stem,args['name']).double()
        info, = rows(OUT/root/stem/'training.csv')
        recheck(net,base,folder,arm_label=info['arms'],**args)
    else:
        run(**args)
