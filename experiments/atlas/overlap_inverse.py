"""Fit the common inverse on fixed chart coordinates. Use training observations only."""
import argparse
from pathlib import Path

import torch

from pilot import OUT,ROOT
from compact_model import features
from coverage_probe import checkpoint
from domain_bound import build
from domain_frame import frames
from domain_readout import weights
from domain_ring import patches
from overlap_residual import decompose,points
from report import rows,table
from step_overlap import overlap
from tangent_direct import data
from verify import encode


def frame(x,d):
    a = x.cpu().numpy()
    b = frames(a,d)
    radius,c = patches(a,b)
    v = torch.as_tensor(b+c[:,:d]).to(x)
    return torch.linalg.qr(v.mT,mode='reduced').Q,torch.as_tensor(radius).to(x)


def outputs(moe,h):
    # The bounded encoder includes both the original and adjusted maps.
    return torch.stack([e(h)[0] for e in moe.experts],1)


def design(moe,x,d):
    h = 8*x
    logits = moe.gate(h)
    gap = logits.amax(1,keepdim=True)-logits
    i,k = (gap<6).nonzero(as_tuple=True)
    tangent,r = frame(x,d)
    def feat(u):
        return outputs(moe,8*u)[i,k]
    df = [torch.func.jvp(feat,(x,),(b,))[1] for b in tangent.unbind(2)]
    return (feat(x),x[i],gap[i,k],torch.stack(df,1),tangent[i].mT,r[i],
            (gap<.5).sum(1)[i]>1)


def solve(inputs,omega,jet,focus):
    f,x,gap,df,b,r,both = inputs
    w = weights(gap,'core')
    if focus:
        # Keep supervision outside the domain, with faster decay past the candidate boundary.
        w = (1.e-7+torch.exp(-16*(gap-.5).clamp_min(0)))*(1.+3.*both)
    def inputs_for_regression(u):
        return features(u,omega)
    a = inputs_for_regression(f)
    gram = a.T@(w[:,None]*a)
    rhs = a.T@(w[:,None]*x)
    if jet:
        # A fixed fraction of each training neighborhood radius supplies length units.
        scale = w*(r*.25).square()/b.size(1)
        for v,t in zip(df.unbind(1),b.unbind(1)):
            da = torch.func.jvp(inputs_for_regression,(f,),(v,))[1]
            gram += da.T@(scale[:,None]*da)
            rhs += da.T@(scale[:,None]*t)
    gram.diagonal().add_(1.e-7)
    return torch.linalg.solve(gram,rhs)


def frequency(omega,seed):
    rng = torch.Generator().manual_seed(seed+141)
    extra = torch.randn(omega.shape,dtype=omega.dtype,generator=rng).to(omega)
    return torch.cat((omega,extra*omega.std()),1)


class Clean(torch.nn.Module):
    """Exact t=.99 formula, solely for the CPU differential audit."""
    def forward(self,x,sigma):
        return 8*x


@torch.no_grad()
def run(cfg):
    state = checkpoint(OUT/cfg.tag/'model.pth')
    cfg.name = state['name']
    early,p = data(cfg)
    path = OUT/cfg.dest
    path.mkdir(exist_ok=False,parents=True)
    net = build(early,state,OUT/cfg.saved/'0.35',cfg.device).double()
    x = net.autoencoder.coordinates(p.raw)
    fits = design(net.moe,x,state['d'])
    dec = net.autoencoder.dec
    family = {}
    if cfg.refit_only:
        family['same_core'] = (dec.omega,solve(fits,dec.omega,False,False))
    else:
        family['base'] = (dec.omega,dec.readout)
        for width,omega in [('same',dec.omega),('wide',frequency(dec.omega,state['seed']))]:
            for mode,jet,focus in [('core',False,False),('jet',True,False),
                                   ('focus',False,True),('both',True,True)]:
                if width=='same' and mode=='core':
                    continue
                family[width+'_'+mode] = (omega,solve(fits,omega,jet,focus))

    # Hold the analytic evaluation set back until every inverse has been fitted.
    test,basis = points(p,cfg.name)
    raw = test[:64].to(x)
    diff = (encode(net,raw)-8*net.autoencoder.coordinates(raw)).abs().max()
    if diff>1.e-10:
        raise ValueError('Invalid endpoint shortcut.')
    net.autoencoder.enc = Clean()
    net.cpu()
    old = rows(OUT/'boundX'/f"{cfg.name}{state['seed']}"/'compatibility.csv')[-1]
    results = []
    for mode,(omega,readout) in family.items():
        dec.omega,dec.readout = omega.cpu(),readout.cpu()
        details = decompose(net,test,basis)
        metrics = overlap(net,test)
        if details['lost']!=metrics['outside'] or details['pairs']!=metrics['ordered_pairs']:
            raise ValueError('Inconsistent overlap audit.')
        if mode=='base':
            for key in ('outside','ordered_pairs','ordered_triples','triple_c1_max','roundtrip_max'):
                if abs(float(metrics[key])-float(old[key]))>1.e-8:
                    raise ValueError('Endpoint mismatch at '+key)
        g = net.moe.gate(encode(net,test))
        f = outputs(net.moe,encode(net,test))
        predictions = torch.cat([net.autoencoder.decode(q) for q in f.flatten(0,1).split(4096)])
        predictions = predictions.unflatten(0,g.shape)
        pred = (predictions*g.softmax(1)[...,None]).sum(1)
        owner = predictions[torch.arange(len(test)),g.argmax(1)]
        def error(a):
            return float((a-test).norm()/(test-test.mean(0)).norm())
        row = dict(name=cfg.name,seed=state['seed'],mode=mode,width=omega.shape[1],
                   norm=float(readout.norm()),match=float(diff),hard=error(owner),
                   soft=error(pred),**details,**metrics)
        print(cfg.name,state['seed'],mode,row['outside'],row['triple_c1_max'],row['soft'],flush=True)
        results.append(row)
    table(path/'overlap.csv',results)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('saved')
    p.add_argument('dest')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--refit-only',action='store_true',help='Matched double-precision position control.')
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(p.parse_args())
