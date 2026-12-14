"""Pointwise frozen-overlap checks on every directed location used by the switch tests."""
import torch

from edge_eval import config,setup
from edge_fit import Shift,interior
from landing_check import locations
from readout_eval import splits
from report import table
from verify import encode


def check(bank,p,i,j):
    base = bank['base']
    counts = {tag:0 for tag in bank if tag!='base'}
    for k in i.unique().tolist():
        for idx in torch.where(i==k)[0].split(512):
            h = encode(base,p[idx])
            s = base.moe.gate(h)
            if ((s.amax(1)-s[:,k]>=.5)|(s.amax(1)-s.gather(1,j[idx,None])[:,0]>=.5)).any():
                raise ValueError('Expected two active charts.')
            # Each row is independent. Summing over rows gives every row gradient.
            with torch.enable_grad():
                raw = s.detach().requires_grad_(True)
                factor = interior(raw,k)
                grad, = torch.autograd.grad(factor.sum(),raw)
            if (factor!=0).any() or (grad!=0).any():
                raise ValueError('Nonzero overlap factor or derivative.')
            original = base.moe.experts[k]
            z = original.encoder(h)
            decoded = base.autoencoder.decode(original.decoder(z))
            for tag in counts:
                net = bank[tag]
                branch = net.moe.experts[k]
                if not isinstance(branch.encoder,Shift) or branch.encoder.gate is not net.moe.gate:
                    raise ValueError('Missing protective factor.')
                u = branch.encoder(h)
                v = net.autoencoder.decode(branch.decoder(u))
                if not torch.equal(z,u) or not torch.equal(decoded,v):
                    raise ValueError('The correction changed an overlap location.')
                counts[tag] += len(idx)
    return counts


@torch.no_grad()
def run(cfg):
    if cfg.train or cfg.sample:
        raise ValueError('Use held-out switch sites.')
    folder,bank,x,scale,ts,ds = setup(cfg)
    records = []
    for split,v in splits(cfg,ds):
        for part,p,i,j in locations(bank['base'],v.double()):
            counts = check(bank,p,i,j)
            if any(value!=len(p) for value in counts.values()):
                raise ValueError('Missing directed overlap sites.')
            records.append(dict(split=split,part=part,n=len(p),**counts))
            print(split,part,len(p),flush=True)
    table(folder/'overlap.csv',records)


if __name__=='__main__':
    run(config())
