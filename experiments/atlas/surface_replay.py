"""Replay the same noisy input and fitted weights with two decoder batch layouts."""
import copy

import torch

from connected_fit import inputs
from pilot import OUT
from report import table
import scale_data
from scale_eval import options
from scale_fit import build
import shared_surface
import surface_window
from verify import probabilities


@torch.no_grad()
def layout(net,u,t):
    """Compare expert loops to the production flattened batch using identical features."""
    def error(a,b):
        return float((a-b).abs().max())

    ae = net.autoencoder
    h = ae.encode(u,t)
    p = probabilities(net.moe,net.moe.gate(h))
    features = torch.stack([e.decoder(e.encoder(h,t)) for e in net.moe.experts],1)
    flat = features.flatten(0,1)
    pieces = features.unbind(1)
    shaped = lambda x:x.unflatten(0,p.shape)
    def difference(fn):
        one = torch.stack([fn(f.contiguous()) for f in pieces],1)
        many = shaped(fn(flat))
        return error(one,many)

    separate = torch.stack([ae.decode(f.contiguous()) for f in pieces],1)
    direct = (p[:,:,None]*separate).sum(1)
    pred,gate = net(u,t)
    torch.testing.assert_close(gate[:,:,0],p)
    grouped = (p[:,:,None]*shaped(ae.decode(flat))).sum(1)
    torch.testing.assert_close(pred,grouped,rtol=0.,atol=0.)
    delta = (pred-direct).abs()
    # Keep the absolute-only threshold separate from the original elementwise test.
    out = dict(noisy_check=float(delta.max()),mixed_ratio=float((delta/(1.+direct.abs())).max()),
               above=int((delta>5.e-5).sum()),grouped=error(pred,grouped))
    if isinstance(ae,shared_surface.Shared):
        x = shaped(ae.base.decode(flat))
        split = torch.stack([ae.layer(v.contiguous()) for v in x.unbind(1)],1)
        out.update(before=difference(ae.base.decode),layer=error(split,shaped(ae.layer(x.flatten(0,1)))))
    else:
        out.update(before=difference(ae.decode),layer=0.)
    return out


@torch.no_grad()
def main(cfg):
    net,_,x,_,ts,_ = inputs(cfg)
    ref = build(net,x,cfg.fit)['base']
    runs = scale_data.training(cfg,x,tracks_only=True)
    points = torch.unique(torch.cat([run.flatten(0,1) for run in runs]),dim=0).to(x)
    models,_ = shared_surface.compare(ref,points)
    other,_ = surface_window.compare(ref,points)
    models.update(other)
    x = x[:128]
    t = torch.linspace(ts,.99,len(x),device=x.device)[:,None]
    noise = torch.randn(x.shape,device=x.device,generator=torch.Generator(device=x.device).manual_seed(31))
    u = t*x+(1.-t)*noise
    batch = []
    for tag,model in models.items():
        single = layout(model,u,t)
        replay = layout(copy.deepcopy(model).double(),u.double(),t.double())
        print(tag,single,replay,flush=True)
        batch.append(dict(tag=tag,**single,**{'double_'+k:v for k,v in replay.items()}))
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    table(dest/'layout.csv',batch)


if __name__=='__main__':
    main(options(spatial=True))
