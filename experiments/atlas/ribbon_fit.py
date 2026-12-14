"""Projected gate learning on a fixed collision screen and ordered time edges."""
import argparse
import copy
import math

import torch
from torch import nn

from arc_access import alternatives
from arc_gate import margin,risk
from arc_search import knots,options,tracks
from connected_fit import inputs
from pilot import OUT
from receiver_fit import signature
from receiver_sites import archive
from report import table
from reserve_route import raw_scores
from ribbon_limit import inactive,inequalities,project,residual,shared
from ribbon_path import diagnostics,excess
from scale_fit import build
from segment_calibrate import attach as calibrate
from segment_calibrate import fit as adjust,sites
from segment_route import radial
from segment_select import load as selected
from verify import encode


def gain(old,raw):
    # |offset| <= 4. Since (1-r^2) <= 2(1-|r|), the final offset stays in [-4,4].
    return 1.5*(1.-((old-raw)/4.).square()).clamp_min(0.)


def kernel(x,c,w):
    a = radial(x,c,w)
    return a/(.25+a.sum(1,keepdim=True))


class Gate(nn.Module):
    def __init__(self,start,ref,c,w,coef):
        super().__init__()
        self.start,self.ref = start,ref
        for key,t in dict(c=c,w=w,coef=coef).items():
            self.register_buffer(key,t)

    def forward(self,h):
        s = self.start(h)
        if not len(self.c):
            return s
        t,x = h[:,-1:],h[:,-1-self.c.size(1):-1]
        v = self.w.square().median()/x.size(1)
        reliability = ((v+(.01/.99)**2)/(v+((1.-t)/t).square())).clamp_max(1.)
        return s+reliability*gain(s,self.ref(h))*(kernel(x,self.c,self.w)@self.coef)


def attach(base,net,state):
    c,w,V = (q.to(next(net.parameters())) for q in state)
    if (c.ndim!=2 or w.shape!=(len(c),) or V.shape!=(len(c),base.moe.n_experts)
            or (V.abs()>1.).any() or (w<=0).any() or
            not all(torch.isfinite(v).all() for v in (c,w,V))):
        raise ValueError('Invalid gate weights.')
    model = copy.deepcopy(net)
    model.moe.gate = Gate(model.moe.gate,copy.deepcopy(base.moe.gate),c,w,V)
    return model.eval()


def cost(s,labels,error,slack=.04):
    """Minimum score movement to exit k at one end and pick accurate winners at both."""
    bad = error>.05
    best = s.amax(2,keepdim=True)
    source = s.gather(2,labels[:,None,None].expand(-1,2,1))
    stay = (best-s).masked_fill(bad,torch.inf).amin(2)
    leave = (torch.maximum(best,source+.5+slack)-s).masked_fill(bad,torch.inf)
    leave = leave.scatter(2,labels[:,None,None].expand(-1,2,1),torch.inf).amin(2)
    return torch.maximum(leave,stay.flip(1)).amin(1)


def centers(points,train,limit=384):
    if not len(points):
        return points,points[:,0]
    idx = torch.randperm(len(points),generator=torch.Generator().manual_seed(17))[:limit]
    c = points[idx.to(train.device)]
    w = torch.cat([torch.cdist(v,train,compute_mode='donot_use_mm_for_euclid_dist')
                   .kthvalue(min(64,len(train)),dim=1).values for v in c.split(128)])
    return c,w.clamp_min(1.e-8)


def apply(data,V):
    A,s,u = data
    return s+u*(A@V).view_as(s)


def prepare(base,net,train,runs,wide,unit):
    points,raw,labels = wide
    old = raw_scores(net,points).view_as(raw)
    live = margin(old,labels).amin(1)>0
    v = points.view(len(labels),2,-1)[live]
    _,err = alternatives(base,v,unit)
    # At most 3 additional units of relative movement are possible.
    wanted = cost(old[live],labels[live],err)<=3.
    focus = v[wanted].flatten(0,1)
    c,w = centers(focus,train[0])

    def basis(x):
        return torch.cat([kernel(t,c,w) for t in x.split(1024)])

    def design(x):
        old = raw_scores(net,x)
        return basis(x),old,gain(old,raw_scores(base,x))

    def matrix(data):
        return tuple(a.float() for a in data)

    a = basis(points)
    g = gain(old,raw)
    roots = a,old,g
    targets = matrix((a.view(len(labels),2,-1)[live][wanted].flatten(0,1),
                      old[live][wanted],g[live][wanted]))
    objective = targets,labels[live][wanted],err[wanted]
    walls = [inequalities(a,g.flatten(0,1),inactive(old,labels))]
    event = sites(net,runs,unit)
    if event is not None:
        x,ij,y,tie = event
        group = torch.cat((x[:,None],y),1).flatten(0,1)
        P,S,U = design(group)
        walls.append(inequalities(P,U,shared(S,ij.repeat_interleave(3,0))))
    wall = tuple(torch.cat(rows) for rows in zip(*walls))

    # One ordered path per original training edge. No connection between trajectories.
    grid = knots(train[2],4)
    knots_flat = grid.flatten(0,1)
    s = raw_scores(net,knots_flat).unflatten(0,grid.shape[:2])
    top = s.topk(2,dim=2).values
    near = ((top[:,:,0]-top[:,:,1])<3.5).any(1)|(s.argmax(2).diff(dim=1)!=0).any(1)
    q = grid[near].flatten(0,1)
    edges = matrix((basis(q),s[near],gain(s[near],raw_scores(base,q).view_as(s[near]))))
    record = dict(total=len(labels),live=int(live.sum()),targets=int(wanted.sum()),kernels=len(c),
                  inactive=len(walls[0][0]),contacts=len(wall[0])-len(walls[0][0]),
                  all_edges=len(s))
    return (c,w),objective,edges,wall,roots,record


def train(objective,edges,walls,trace,steps):
    target,k,e = objective
    K = target[1].size(2)
    V = target[0].new_zeros((target[0].size(1),K),requires_grad=True)
    if not len(k):
        return V.detach()
    anchor = edges[1]
    start = excess(anchor)
    tv0 = .5*anchor.softmax(2).diff(dim=1).abs().sum((1,2))
    wall = tuple(a.float() if a.is_floating_point() else a for a in walls)
    opt = torch.optim.Adam([V],lr=.035)
    with torch.enable_grad():
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            value = cost(apply(target,V),k,e)
            # Emphasize crossings close enough to resolve without moving a distant seam.
            loss = (value/(.35+value)).sum()
            charge = residual(wall,V).relu()
            loss = loss+4.*charge.square().sum()
            updated = apply(edges,V)
            delta = updated-anchor
            loss = loss+.03*delta.square().sum()/5.+.001*V.square().sum()
            if trace:
                tv = .5*updated.softmax(2).diff(dim=1).abs().sum((1,2))
                loss = loss+3.*(excess(updated)-start).relu().sum()+(tv-tv0).relu().sum()
            loss.backward()
            opt.step()
            with torch.no_grad():
                V.clamp_(-1.,1.)
    return V.detach()


def restore(base,x,routes,calib,params):
    net = selected(base,x,routes,calib)['normal']
    data = torch.load(OUT/params/'ribbon.pth',map_location='cpu',weights_only=True)
    if data['source']!=signature(net,x):
        raise ValueError('Mismatched gate or observations.')
    bank = dict(base=base,normal=net)
    for tag,V in data['coefficients'].items():
        bank[tag] = attach(base,net,(*data['basis'],V))
    bank['align'] = calibrate(base,bank['trace'],data['align'])
    return bank


@torch.no_grad()
def run(cfg):
    if not cfg.train or cfg.sample or cfg.steps<1:
        raise ValueError('Only training trajectories are allowed.')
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
    print(info,flush=True)
    table(folder/'screen.csv',[info])
    labels = wide[2]
    was = margin(roots[1],labels).amin(1)>0
    coeff,rows = {},[]

    def record(tag,V,scale):
        current = margin(apply(roots,V),labels).amin(1)>0
        now = diagnostics(apply(edges,V.float()))
        violations = residual(wall,V)>1.e-10
        row = dict(tag=tag,scale=scale,live=int(current.sum()),added=int((current&~was).sum()),
                   removed=int((~current&was).sum()),violations=int(violations.sum()),**now)
        rows.append(row)
        print(row,flush=True)
        if tag in ('protected','trace') and (row['added'] or row['violations']):
            raise ValueError('Infeasible training projection.')

    V = train(objective,edges,wall,False,cfg.steps).double()
    record('normal',torch.zeros_like(V),1.)
    record('free',V,1.)
    coeff['free'] = V.cpu()
    for tag in ('protected','trace'):
        if tag=='trace':
            V = train(objective,edges,wall,True,cfg.steps).double()
        W,factor = project(wall,V,cycles=80)
        record(tag,W,factor)
        coeff[tag] = W.cpu()
    model = attach(base,net,(*basis,W))
    d = base.moe.experts[0].encoder(encode(base,packed[0][:3])).size(1)
    state,stat = adjust(base,model,runs,unit,d=d)
    end = calibrate(base,model,state)
    # Recheck actual network scores, including t=.99 preprocessing and calibration.
    for tag,candidate in [('trace',model),('align',end)]:
        actual = raw_scores(candidate,wide[0]).view_as(roots[1])
        if tag=='trace':
            torch.testing.assert_close(actual,apply(roots,W),atol=1.e-8,rtol=1.e-8)
        current = margin(actual,labels).amin(1)>0
        stat[tag+'_live'] = int(current.sum())
        stat[tag+'_added'] = int((current&~was).sum())
    table(folder/'fit.csv',rows)
    table(folder/'align.csv',[stat])
    torch.save(dict(source=signature(net,x),basis=tuple(q.cpu() for q in basis),
                    coefficients=coeff,align=tuple(a.cpu() for a in state)),folder/'ribbon.pth')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('routes','calib','search'):
        p.add_argument('--'+key,required=True)
    p.add_argument('--steps',type=int,default=180)
    run(options(p))
