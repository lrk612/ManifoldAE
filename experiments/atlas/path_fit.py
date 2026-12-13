"""Test open-chain alignment and endpoint augmentation with unchanged scalar experts."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

from pilot import OUT, ROOT, smooth, save_state
from coverage_probe import checkpoint
from pde_transfer import SpatialMoEBottleneckNet, fit, pde, prior, even, evaluate
from path_probe import order
from report import table


def path_scores(x,ids):
    """Distinguish nearby turns with graph length. Return scores in the input order."""
    y = x[ids]
    lengths = torch.cat([torch.zeros_like(y[:1,0]),(y[1:]-y[:-1]).norm(dim=1)])
    s = torch.empty_like(lengths)
    s[ids] = lengths.double().cumsum(0).to(x)
    return s[:,None].cpu().numpy()


def pool(x,mode,dest):
    # The screen sees a shuffled cloud. Neither labels nor data order define edges.
    shuffle = torch.randperm(len(x),generator=torch.Generator().manual_seed(1))
    chain = order(x[shuffle])
    if chain is None or mode=='matched':
        return x,None
    ids = shuffle[chain]
    if mode in ('expand','both'):
        from path_extension import extend
        left,right,report = extend(x[ids])
        table(dest/'extension.csv',report)
        n = len(x)
        x = torch.cat([x,left,right])
        ids = torch.cat([torch.arange(n,n+len(left)),ids,torch.arange(n+len(left),len(x))])
    return x,ids


def run(cfg):
    name = cfg.name
    folder = OUT/cfg.tag
    folder.mkdir(parents=True,exist_ok=False)
    pde.RAW = cfg.source/'data/raw'
    data = pde.load_data(name)
    raw = data['diffusion_train']
    root = cfg.source/'log'/name/f'x{raw.shape[1]}_z64/seed1'
    stats = checkpoint(root/'normalization.pth')
    x = (raw-stats['center'])/stats['scale']
    if not torch.allclose(x.mean(0),torch.zeros_like(x[0]),atol=1.e-5):
        raise ValueError('Check training normalization.')
    train,ids = pool(x,cfg.mode,folder)
    n = len(train)
    base = checkpoint(OUT/'pde_transfer/matched'/f'{name}_refined.pth')
    opts = SimpleNamespace(**base['args'])
    if cfg.seed is not None:
        if cfg.mode=='matched':
            raise ValueError('The archived baseline has its own seed.')
        opts.seed = cfg.seed
    ts = base['ts']
    def network():
        return SpatialMoEBottleneckNet(data['field_shape'],64,1,2).to(cfg.device).eval()
    teacher = network().autoencoder.requires_grad_(False)
    teacher.load_state_dict(checkpoint(root/'model.pth'))
    torch.manual_seed(opts.seed)
    net = network()
    net.autoencoder.load_state_dict(teacher.state_dict())
    smooth(net.autoencoder,opts.beta)
    smooth(net.moe,opts.local_beta)
    if ids is None:
        net.load_state_dict(base['model'])
    else:
        if cfg.mode in ('path','both'):
            features = path_scores(train,ids)
            opts.align = .2
        else:
            # The size of an augmented pool must not move the optimizer RNG.
            with torch.random.fork_rng():
                torch.manual_seed(opts.seed)
                u,s,_ = torch.pca_lowrank(train.to(cfg.device),q=32,center=True,niter=4)
            features = (u*s).cpu().numpy()
        adj = prior(features,1,2,opts.nn,opts.seed,spread=opts.spread)
        train = train.to(cfg.device)
        fit(net,train,ts,adj,opts,teacher=teacher)
        fit(net,train,ts,adj,opts,refine=True)
        del train
    save_state(folder/f'{name}.pth',dict(base,model=net.state_dict(),args=vars(opts),
                                         mode=cfg.mode,used=ids is not None,n=n))
    # Evaluation uses the original splits and original error scale.
    ref = data['evaluation_scale']
    if name=='lo':
        sample = even(data['train'].flatten(0,1),2048).to(cfg.device)
        ref = (sample-sample.mean(0)).square().mean().sqrt()
    scale = stats['scale'].item()/ref.item()
    rows = []
    for part in ('train','val','test'):
        tracks = ((data[part]-stats['center'])/stats['scale']).to(cfg.device)
        for row in evaluate(name,cfg.mode,net,tracks,scale,ts,part=='test'):
            rows.append(dict(split=part,used=int(ids is not None),n=n,seed=opts.seed,**row))
    table(folder/'scores.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=['lo','cylinder'])
    p.add_argument('tag')
    p.add_argument('mode',choices=['matched','control','path','expand','both'])
    p.add_argument('--seed',type=int)
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(p.parse_args())
