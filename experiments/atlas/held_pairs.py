"""Check candidate charts on all training, unseen and cross-split pairs."""
import argparse
from pathlib import Path

import torch

from pilot import OUT, ROOT
from verify import encode
from connected_fit import inputs, scoring
from coverage_probe import checkpoint
from flow_test import heldout
from report import table


@torch.no_grad()
def pair_stats(x,r,z,cut,block=256):
    """Columns are train/train, test/test, train/test. Count each unordered pair once."""
    totals = x.new_zeros((3,3))
    high = x.new_zeros(3)
    low = x.new_full((3,),float('inf'))
    for start in range(0,len(x),block):
        end = min(start+block,len(x))
        def dist(p):
            return torch.cdist(p[start:end],p[start:],compute_mode='donot_use_mm_for_euclid_dist')
        dx = dist(x)
        use = torch.triu(dx>1.e-12,diagonal=1)
        rho = dist(r)/dx.clamp_min(1.e-12)
        dz = dist(z)/dx.clamp_min(1.e-12)
        m = max(0,cut-start)
        for b,(row,col) in enumerate(((slice(m),slice(m)),(slice(m,None),slice(m,None)),
                                      (slice(m),slice(m,None)))):
            mask = use[row,col]
            if not mask.numel():
                continue
            val = rho[row,col]
            ratio = dz[row,col]
            totals[b,0] += mask.sum()
            totals[b,1] += ((val>=1)&mask).sum()
            totals[b,2] += ((ratio<=1.e-10)&mask).sum()
            high[b] = torch.maximum(high[b],val.masked_fill(~mask,0.).amax())
            low[b] = torch.minimum(low[b],ratio.masked_fill(~mask,float('inf')).amin())
    result = {}
    for key,(n,bad,flat),hi,lo in zip(('train','test','cross'),totals.tolist(),high.tolist(),low.tolist()):
        result.update({key+'_pairs':int(n),key+'_bad':int(bad),key+'_flat':int(flat),
                       key+'_rho':hi if n else None,key+'_min_slope':lo if n else None})
    return result


@torch.no_grad()
def check(net,x,test):
    """Normalize both splits by the training radius. Never change the support threshold."""
    radius = (x-x.mean(0)).square().sum(1).mean().sqrt()
    points = torch.cat([x,test])
    h = torch.cat([encode(net,a) for a in points.split(512)])
    scores = net.moe.gate(h)
    support = scores.amax(1,keepdim=True)-scores<.5
    for k,expert in enumerate(net.moe.experts):
        mask = support[:,k]
        count = int(mask[:len(x)].sum())
        external = int(mask[len(x):].sum())
        p = points[mask]
        f,z = expert(h[mask])
        residual = net.autoencoder.decode(f)-p
        err = residual.norm(dim=1)/radius
        if not torch.isfinite(err).all() or not torch.isfinite(z).all():
            raise FloatingPointError('Nonfinite chart prediction.')
        yield dict(expert=k,owned=int((scores[:len(x)].argmax(1)==k).sum()),
                   train_support=count,test_support=external,
                   train_errors=int((err[:count]>.05).sum()),test_errors=int((err[count:]>.05).sum()),
                   max_train=float(err[:count].max()) if count else None,
                   max_test=float(err[count:].max()) if external else None,
                   **pair_stats(p,residual,z,count))


def run(cfg):
    dest = OUT/cfg.tag/'pairs.csv'
    if dest.exists():
        raise FileExistsError(dest)
    net,_,x,_,_,ds = inputs(cfg)
    test = ds if cfg.name=='ks' else heldout(ds,20261215)
    test = test.flatten(0,1).to(cfg.device,dtype=torch.double)
    x = x.double()
    rows = []
    for key in cfg.modes:
        name = key.removesuffix('_bounded')
        folder = OUT/cfg.start if name=='bridge' else OUT/cfg.tag/name
        net.float().load_state_dict(checkpoint(folder/f'{cfg.name}.pth')['model'])
        net.double()
        model = scoring({name:net},x)[key] if name!=key else net
        records = list(check(model,x,test))
        header = dict(name=cfg.name,K=len(records),tag=key,split='standard' if cfg.name=='ks' else 20261215)
        print(key,*(sum(v[s+'_bad'] for v in records) for s in ('train','test','cross')),flush=True)
        rows.extend(dict(**header,**r) for r in records)
    table(dest,rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=('ks','lorenz'))
    p.add_argument('tag')
    p.add_argument('start')
    p.add_argument('--modes',nargs='+',default=['bridge','clean','noisy'])
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(p.parse_args())
