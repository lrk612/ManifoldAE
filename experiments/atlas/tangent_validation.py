"""Compare routing and expert derivatives on analytic meshes and held-out trajectories."""
import argparse
from pathlib import Path

import torch
from scipy.spatial import cKDTree

from pilot import OUT,ROOT,SHAPES,load,prepare
from chord_check import splits
from coverage_probe import fields,checkpoint
from flow_test import heldout
from report import table
from soft_tangent import tangent_terms
from topology import _mesh,ManifoldDataset


def directions(tracks):
    """Never take a temporal difference across trajectory boundaries."""
    v = tracks.roll(-1,1)-tracks.roll(1,1)
    v[:,0],v[:,-1] = tracks[:,1]-tracks[:,0],tracks[:,-1]-tracks[:,-2]
    x = tracks.flatten(0,1).double()
    v = v.flatten(0,1).double()
    use = v.norm(dim=1)>1.e-10
    yield 'trajectory',x[use],torch.nn.functional.normalize(v[use],dim=1)[:,:,None]
    # This estimates a plane on the evaluation cloud. It need not be the tangent.
    y = x.cpu().numpy()
    idx = cKDTree(y).query(y,k=32)[1]
    b,s = [],[]
    for ids in torch.as_tensor(idx,device=x.device).split(256):
        u = x[ids]
        u = u-u.mean(1,keepdim=True)
        val,vec = torch.linalg.eigh(u.transpose(1,2)@u)
        b.append(vec[:,:,-2:])
        s.append(val[:,-2]>.05**2*val[:,-1])
    keep = torch.cat(s)
    yield 'pca32',x[keep],torch.cat(b)[keep]


@torch.no_grad()
def probe(net,x,basis):
    if not len(x):
        raise ValueError('No evaluable directions.')
    net = net.double().eval().requires_grad_(False)
    vals = [tangent_terms(net,a,b) for a,b in zip(x.split(512),basis.split(512))]
    total,routing,branch,product,overlap = (torch.cat(col) for col in zip(*vals))
    if not torch.isfinite(torch.stack([total,routing,branch,product])).all():
        raise ValueError('Nonfinite derivative.')
    return dict(K=net.moe.n_experts,directions=basis.shape[2],n=len(x),overlap=int(overlap.sum()),
                soft_bad=int((total>=1).sum()),branch_bad=int((branch>=1).sum()),
                added=int(((total>=1)&(branch<1)).sum()),removed=int(((total<1)&(branch>=1)).sum()),
                overlap_bad=int(((total>=1)&overlap).sum()),soft_max=float(total.max()),
                soft_p95=float(total.quantile(.95)),routing_max=float(routing.max()),
                routing_p95=float(routing.quantile(.95)),branch_max=float(branch.max()),
                product_max=float(product.max()))


def run(cfg):
    folder = OUT/cfg.tag
    folder.mkdir(parents=True,exist_ok=False)
    values = []
    def record(name,tag,net,mode,n,x,basis):
        if getattr(cfg,'supported',False):
            from implicit_mix import Supported
            if not isinstance(net.moe,Supported):
                net.moe = Supported(net.moe)
        row = dict(name=name,tag=tag,basis=mode,excluded=n-len(x),**probe(net,x,basis))
        print(name,tag,mode,row['soft_bad'],row['branch_bad'],row['added'],flush=True)
        values.append(row)

    for name in SHAPES:
        orig,basis = _mesh(name,16384 if name=='circle' else 128)[:2]
        pr = torch.as_tensor(ManifoldDataset(name,high_dim=64,seed=1).projection_matrix,
                             device=cfg.device,dtype=torch.double)
        x = torch.as_tensor(orig,device=cfg.device)@pr.T
        frame = torch.linalg.qr(pr@torch.as_tensor(basis,device=cfg.device),mode='reduced').Q
        record(name,'matched12',load(name,'matched12',cfg.device),'mesh',len(x),x,frame)
    tracks = heldout(prepare('lorenz',1)[0],20261218).to(cfg.device)
    for mode,x,frame in directions(tracks):
        for k in (3,0,1,2):
            tag = f'combinedG/{k}/clean'
            record('lorenz',tag,load('lorenz',tag,cfg.device),mode,tracks.numel()//tracks.size(2),x,frame)
    cfg.name,cfg.bursts = 'ks',True
    a,_,models = fields('ks',cfg,('matched',))
    tracks = next(splits(cfg,a))[1]
    for mode,x,frame in directions(tracks):
        for tag in ('combinedG/ks/clean','encodeI/ks/derivative'):
            net = models['matched'].to(device=cfg.device,dtype=torch.float)
            net.load_state_dict(checkpoint(OUT/tag/'ks.pth')['model'])
            record('ks',tag,net,mode,tracks.numel()//tracks.size(2),x,frame)
    table(folder/'transfer.csv',values)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('--supported',action='store_true')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(p.parse_args())
