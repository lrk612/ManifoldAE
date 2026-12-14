"""Remove only spatial coefficients responsible for a failed linear gate constraint."""
import argparse
import math

import torch

from arc_gate import margin,risk
from arc_search import options,tracks
from connected_fit import inputs
from pilot import OUT
from receiver_fit import signature
from receiver_sites import archive
from report import table
from reserve_route import raw_scores
from ribbon_fit import apply,attach,prepare,train
from ribbon_limit import project,residual
from ribbon_path import diagnostics
from scale_fit import build
from segment_calibrate import attach as calibrate
from segment_calibrate import fit as adjust
from segment_select import load as selected
from verify import encode


@torch.no_grad()
def local(walls,V,rounds=128):
    """Each cut stays feasible if the surviving kernel rows are shrunk again."""
    if not torch.isfinite(V).all() or (V.abs()>1.).any():
        raise ValueError('Expected bounded finite coefficients.')
    A,j,k,p,q,b = walls
    if (b<0).any():
        raise ValueError('Infeasible origin.')
    W = V.clone()
    for it in range(rounds):
        bad = torch.where(residual(walls,W)>0)[0]
        if not len(bad):
            return W,it
        # Use the positive part of each center's signed contribution. Scaling
        # a whole row preserves all within-center cancellations for that wall.
        weight = A[bad]*(W.T[j[bad]]*p[bad,None]-W.T[k[bad]]*q[bad,None]).relu()
        # Cap the largest contributions first. Water filling gives a common
        # height h per wall with sum(min(weight_l,h)) equal to its slack.
        sorted_w = weight.sort(1).values
        below = sorted_w.cumsum(1)-sorted_w
        count = torch.arange(weight.size(1),0,-1,device=weight.device)
        h = ((.999*b[bad,None]-below)/count).amax(1,keepdim=True).clamp_min(0.)
        factor = torch.where(weight>h,h/weight.clamp_min(1.e-300),1.).amin(0)
        W *= factor[:,None]
    if not (residual(walls,W)>0).any():
        return W,rounds
    raise ArithmeticError('Local gate constraints did not converge.')


def restore(base,x,routes,calib,folder):
    net = selected(base,x,routes,calib)['normal']
    state = torch.load(OUT/folder/'local.pth',map_location='cpu',weights_only=True)
    if state['source']!=signature(net,x):
        raise ValueError('Different training observations or gate.')
    bank = dict(normal=net)
    for key,W in state['weights'].items():
        bank[key] = attach(base,net,(*state['basis'],W))
    bank['smooth'] = calibrate(base,bank['ordered'],state['adjust'])
    return bank


@torch.no_grad()
def run(cfg):
    if not cfg.train or cfg.sample or cfg.steps<1:
        raise ValueError('Need training observations.')
    raw,_,x,scale,_,ds = inputs(cfg)
    base = build(raw,x,cfg.fit)['base'].double().eval().requires_grad_(False)
    net = selected(base,x,cfg.routes,cfg.calib)['normal']
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=False,parents=True)
    (_,paths), = tracks(cfg,x,ds)
    runs = [v.double() for v in paths]
    unit = scale/math.sqrt(x.size(1))
    packed,cache = archive(base,paths,cfg.search,'train')
    wide = risk(base,packed,cache)
    basis,objective,edges,wall,roots,info = prepare(base,net,packed,runs,wide,unit)
    previous = torch.load(OUT/cfg.previous/'ribbon.pth',map_location='cpu',weights_only=True)
    if (signature(net,x)!=previous['source'] or
            any(not torch.equal(t.cpu(),q) for t,q in zip(basis,previous['basis']))):
        raise ValueError('Changed basis or observations.')
    labels = wide[2]
    was = margin(roots[1],labels).amin(1)>0
    weights,rows = {},[]
    for tag in ('local','ordered'):
        V = (previous['coefficients']['free'].to(x.device) if tag=='local' else
             train(objective,edges,wall,True,cfg.steps).double())
        H,factor = project(wall,V,cycles=80)
        if factor<=0:
            raise ValueError('Degenerate radial rescaling.')
        W,loops = local(wall,(H/factor).clamp(-1.,1.))
        actual = apply(roots,W)
        current = margin(actual,labels).amin(1)>0
        if (current&~was).any() or (residual(wall,W)>1.e-10).any():
            raise ArithmeticError('Failed a training constraint.')
        checked = attach(base,net,(*basis,W))
        torch.testing.assert_close(raw_scores(checked,wide[0]).view_as(actual),actual,
                                   atol=1.e-8,rtol=1.e-8)
        retained = W.norm()/V.norm().clamp_min(1.e-12)
        rows.append(dict(tag=tag,cycles=loops,radial=factor,retained=float(retained),
                         live=int(current.sum()),removed=int((was&~current).sum()),
                         added=int((current&~was).sum()),**diagnostics(apply(edges,W.float()))))
        print(rows[-1],flush=True)
        weights[tag] = W.cpu()
    d = base.moe.experts[0].encoder(encode(base,packed[0][:3])).size(1)
    state,stat = adjust(base,checked,runs,unit,d=d)
    end = calibrate(base,checked,state)
    live = margin(raw_scores(end,wide[0]).view_as(actual),labels).amin(1)>0
    stat.update(live=int(live.sum()),added=int((live&~was).sum()),removed=int((was&~live).sum()))
    table(folder/'local.csv',rows)
    table(folder/'adjust.csv',[stat])
    torch.save(dict(source=signature(net,x),basis=previous['basis'],weights=weights,
                    adjust=tuple(a.cpu() for a in state)),folder/'local.pth')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('routes','calib','search','previous'):
        p.add_argument('--'+key,required=True)
    p.add_argument('--steps',type=int,default=180)
    run(options(p))
