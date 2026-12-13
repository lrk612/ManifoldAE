"""Best possible edge-consistent hard routing for frozen expert outputs on a finite graph."""
import argparse
from pathlib import Path
import torch

from pilot import OUT, ROOT, SHAPES, prepare, load
from coverage_probe import fields, SYSTEMS
from flow_test import heldout
from report import table
from topology import _mesh
from verify import encode


def limits(error,owner,edges,tol=.05):
    """All endpoints assigned to a chart must be reconstructible by that chart."""
    if not torch.isfinite(error).all() or (error<0).any():
        raise ValueError('Expected finite, nonnegative reconstruction errors.')
    a,b = edges
    cost = error.clone()
    for i,j in ((a,b),(b,a)):
        cost.scatter_reduce_(0,i[:,None].expand(-1,error.shape[1]),error[j],reduce='amax')
    point = error.amin(1)
    best = cost.amin(1)
    actual = cost.gather(1,owner[:,None]).flatten()
    return dict(n=len(error),edges=len(a),no_expert=int((point>tol).sum()),
                no_common=int((best>tol).sum()),actual_bad=int((actual>tol).sum()),
                single_floor=float(point.max()),graph_floor=float(best.max()),
                actual_max=float(actual.max()),best_p99=float(best.quantile(.99)))


def trajectory(tracks):
    ids = torch.arange(tracks.shape[0]*tracks.shape[1]).view(tracks.shape[:2])
    return tracks.flatten(0,1),(ids[:,:-1].flatten(),ids[:,1:].flatten())


def cases(name,cfg):
    if name in SYSTEMS:
        tracks,scale,models = fields(name,cfg,('v7','matched'))
        x,edges = trajectory(tracks)
    elif name=='lorenz':
        ds,train,*_ = prepare(name,1)
        x,edges = trajectory(heldout(ds))
        scale = 1./(train-train.mean(0)).square().mean().sqrt().item()
        tags = ['base','flow8R']+[f'risk{i}/r0' for i in range(4)]
        if cfg.extension:
            tags = [f'extend{i}/n{k}' for i in range(4) for k in (8,40)]
        models = {tag:load(name,tag) for tag in tags}
    else:
        ds = prepare(name,1)[0]
        q,_,ij,*_ = _mesh(name,128**2 if name=='circle' else 128)
        x = torch.from_numpy(q@ds.projection_matrix.T).float()
        scale = 1./(x-x.mean(0)).square().mean().sqrt().item()
        edges = torch.as_tensor(ij.T.copy(),dtype=torch.long)
        tags = ('riskS/r0','extendS/n8') if cfg.extension else ('base','matched12')
        models = {tag:load(name,tag) for tag in tags}
    return x,edges,scale,models


@torch.no_grad()
def evaluate(name,cfg):
    folder = OUT/'graph_limit'
    folder.mkdir(exist_ok=True)
    stem = f'extension_{name}' if cfg.extension else name
    dest = folder/f'{stem}.csv'
    if dest.exists():
        raise FileExistsError(dest)
    x,edges,scale,models = cases(name,cfg)
    results = []
    for tag,net in models.items():
        net = net.to(cfg.device).eval()
        errors,owner = [],[]
        for pts in x.split(64 if x.shape[1]>1024 else 512):
            block = pts.to(cfg.device)
            h = encode(net,block)
            f,p = net.moe.expert_outputs(h)
            y = net.autoencoder.decode(f.flatten(0,1)).unflatten(0,p.shape)
            errors.append((y-block[:,None]).square().mean(2).sqrt().cpu()*scale)
            owner.append(p.argmax(1).cpu())
        stats = limits(torch.cat(errors),torch.cat(owner),edges)
        row = dict(name=name,tag=tag,K=net.moe.n_experts,**stats)
        results.append(row)
        print(row,flush=True)
    table(dest,results)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('names',nargs='+',choices=[*SHAPES,*SYSTEMS,'lorenz'])
    p.add_argument('--device',default='cuda')
    p.add_argument('--extension',action='store_true',help='Compare the neighborhood-extension checkpoints.')
    p.add_argument('--source',type=Path,default=ROOT)
    args=p.parse_args()
    if args.extension and any(s in SYSTEMS for s in args.names):
        p.error('Extension checkpoints use the 64-dimensional observation model.')
    torch.set_num_threads(1)
    for system in args.names:
        evaluate(system,args)
