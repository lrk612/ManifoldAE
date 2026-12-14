"""Refine the comparison mesh without refitting the charts or changing support."""
import torch

from pilot import OUT
from coverage_probe import checkpoint
from implicit_check import trained,step
from inverse_audit import arguments
from overlap_inverse import Clean
from report import table
from tangent_direct import data
from topology import _mesh
from verify import encode


def slack(net,h):
    s = net.moe.gate(h)
    return .5+s-s.amax(1,keepdim=True)


def audit(net,x):
    h = encode(net,x)
    m = slack(net,h)
    if not torch.isfinite(m).all():
        raise ArithmeticError('Nonfinite input margin.')
    use = m>0
    pairs,lost,worst,margin = 0,0,0.,.5
    for k,e in enumerate(net.moe.experts):
        # Decode each source once, including when there are several destinations.
        valid = use & use[:,k,None]
        valid[:,k] = False
        ids = torch.where(valid.any(1))[0]
        for idx in ids.split(2048):
            if not len(idx):
                continue
            y = net.autoencoder.decode(e(h[idx])[0])
            new = slack(net,encode(net,y))[valid[idx]]
            if not torch.isfinite(new).all():
                raise ArithmeticError('Nonfinite margin.')
            pairs += new.numel()
            lost += int((new<=0).sum())
            margin = min(margin,float(new.min()))
            worst = max(worst,float((y-x[idx]).norm(dim=1).max()))
    radius = float((x-x.mean(0)).norm()/len(x)**.5)
    if not radius>0:
        raise ValueError('Need a positive observation radius.')
    return dict(n=len(x),ordered_pairs=pairs,outside=lost,worst=worst/radius,
                minimum=margin if pairs else None)


@torch.no_grad()
def run(cfg):
    state = checkpoint(OUT/cfg.tag/'model.pth')
    cfg.name = state['name']
    _,p = data(cfg)
    net,fit = trained(state,OUT/cfg.saved/'0.35',p,cfg.device,.1)
    net.autoencoder.enc = Clean()
    dest = OUT/cfg.dest
    dest.mkdir(exist_ok=False,parents=True)
    table(dest/'constraint.csv',[fit])
    record = []
    for n in (96,192,384):
        raw = _mesh(cfg.name,n)[0]
        test = torch.as_tensor(raw@p.info['ds'].projection_matrix.T,device=cfg.device)
        for steps in (3,7):
            step(net,steps)
            row = dict(name=cfg.name,seed=state['seed'],grid=n,steps=steps,
                       actual=net.moe.experts[0].decoder.steps,**audit(net,test))
            record.append(row)
            print(row,flush=True)
    table(dest/'grid.csv',record)


if __name__=='__main__':
    run(arguments().parse_args())
