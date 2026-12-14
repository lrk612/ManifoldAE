"""Choose the exit side and its receiving chart together during optimization."""
import argparse
import copy
import math

import torch
from torch import nn

from arc_access import alternatives,conflicts
from arc_gate import margin,risk,variation
from arc_search import tracks
from connected_fit import inputs
from pilot import OUT
from receiver_fit import signature
from receiver_sites import archive
from report import table
from reserve_eval import bank_for
from reserve_fit import options_for
from scale_fit import build
from segment_calibrate import attach as calibrate
from segment_calibrate import fit as adjust
from segment_route import radial
from verify import encode


def move(offset,value):
    """Compose bounded logit changes without clipping the final scores."""
    # tanh(a+b) - tanh(a), where offset = 4*tanh(a). Strictly bound tanh(b).
    r = (offset/4.).clamp(-1.,1.)
    v = .999*torch.tanh(value)
    return 4.*v*(1.-r.square())/(1.+r*v)


class Gate(nn.Module):
    def __init__(self,start,ref,c,w,coef):
        super().__init__()
        self.start,self.ref = start,ref
        for key,t in dict(c=c,w=w,coef=coef).items():
            self.register_buffer(key,t)

    def forward(self,h):
        old = self.start(h)
        if not len(self.c):
            return old
        t,x = h[:,-1:],h[:,-1-self.c.size(1):-1]
        v = self.w.square().median()/x.size(1)
        reliability = ((v+(.01/.99)**2)/(v+((1.-t)/t).square())).clamp_max(1.)
        return old+reliability*move(old-self.ref(h),radial(x,self.c,self.w)@self.coef)


def attach(base,start,state):
    c,w,coef = (q.to(next(base.parameters())) for q in state)
    if (w.shape!=(len(c),) or coef.shape!=(len(c),start.moe.n_experts) or
            not (w>0).all() or not all(torch.isfinite(v).all() for v in (c,w,coef))):
        raise ValueError('Invalid gate state.')
    net = copy.deepcopy(start)
    net.moe.gate = Gate(net.moe.gate,copy.deepcopy(base.moe.gate),c,w,coef)
    return net.eval()


def eligibility(k,err,reference):
    """Keep reliable candidates that could win within the original logit budget."""
    idx = k[:,None,None,None].expand(-1,2,err.size(2),1)
    ref = reference.gather(3,idx)
    need = torch.maximum(ref+.52,reference.amax(3,keepdim=True))-reference
    valid = (err<=.05).all(2)&(need.amax(2)<8.)
    valid.scatter_(2,k[:,None,None].expand(-1,2,1),False)
    return valid


def transfer(s,k,eligible):
    """Min over sides and receivers, max over sites. Even a current winner has a gradient."""
    source = s.gather(3,k[:,None,None,None].expand(-1,2,s.size(2),1))
    # The receiver must beat k by .52 and reach the maximum score on the same arc.
    exit_gap = (source+.52-s).relu().amax(2)
    ownership = (s.amax(3,keepdim=True)-s).amax(2)
    cost = exit_gap.square()+ownership.square()
    return cost.masked_fill(~eligible,torch.inf).flatten(1).min(1)


def basis(p,train,limit=512):
    # Both sides get centers. Never choose centers from the test trajectories.
    c = torch.unique(p[:,:,3].flatten(0,1),dim=0)
    idx = torch.randperm(len(c),generator=torch.Generator().manual_seed(11))[:limit]
    c = c[idx.to(train.device)]
    w = torch.cat([torch.cdist(u,train,compute_mode='donot_use_mm_for_euclid_dist')
                   .kthvalue(min(16,len(train)),dim=1).values for u in c.split(128)])
    return c,w.clamp_min(1.e-8)


def raw_scores(base,p):
    return torch.cat([base.moe.gate(encode(base,q)) for q in p.split(1024)])


def fit(base,start,packed,cache,all_roots,unit,steps,mode):
    if mode not in ('point','arc'):
        raise ValueError('Expected point or arc.')
    train,edges,_ = packed
    K = start.moe.n_experts
    data = conflicts(start,packed,cache,unit)
    count = 0 if data is None else len(data[0])
    empty = (train[:0],train[:0,0],train.new_empty(0,K))
    log = dict(mode=mode,active=count,eligible=0,kernels=0,switched=0,met=0,inside=count,added=0)
    if not count:
        return empty,log
    k,p,s,e,_,_ = data
    ref = raw_scores(base,p.flatten(0,2)).view_as(s)
    step = 1 if mode=='point' else p.size(2)
    valid = eligibility(k,e[:,:,:step],ref[:,:,:step])
    use = valid.any((1,2))
    if not use.any():
        return empty,log
    c,w = basis(p[use],train)
    log.update(eligible=int(use.sum()),kernels=len(c))
    k,p,valid = k[use],p[use,:,:step].flatten(0,2),valid[use]
    P = s[use,:,:step].float()
    def design(x):
        return torch.cat([radial(q,c,w).float() for q in x.split(1024)])
    A,F = design(train),design(p)
    prior,err = alternatives(start,train[:,None],unit)
    old = prior[:,0].float()
    offset = (prior[:,0]-raw_scores(base,train)).float()
    left = (s[use,:,:step]-ref[use,:,:step]).float()
    bad = err[:,0]>.05
    gap = old.amax(1,keepdim=True)-old
    order = variation(old,edges,8.)
    roots,s0,labels = all_roots
    buffer = torch.cat([start.moe.gate(encode(start,q)) for q in roots.split(1024)]).view_as(s0)
    before = margin(buffer,labels).amin(1).float()
    G = design(roots)
    delta = (buffer-s0).float()
    buffer = buffer.float()
    initial = transfer(P,k,valid).indices
    V = train.new_zeros((len(c),K),dtype=torch.float32,requires_grad=True)
    opt = torch.optim.Adam([V],lr=.012)
    def predict():
        return P+move(left,(F@V).view_as(P))
    def risk_now():
        updated = buffer+move(delta,(G@V).view_as(buffer))
        return margin(updated,labels).amin(1)
    with torch.enable_grad():
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            cost = transfer(predict(),k,valid).values
            # Reduce the weight of distant, nearly unreachable candidates.
            fit_loss = 2.*((1.+cost).sqrt()-1.).sum()
            dx = move(offset,A@V)
            q = old+dx
            loss = (gap.clamp_max(.5)+q-q.amax(1,keepdim=True)).relu()
            damage = (loss.square()*bad).sum()
            leak = ((risk_now()-before.clamp_min(-.05)).relu().square()*(before<=0)).sum()
            value = (fit_loss+4.*leak+.5*order(dx))/len(k)
            value = value+(20.*damage+.04*dx.square().sum())/len(train)+.001*V.square().mean()
            value.backward()
            opt.step()
    if not torch.isfinite(V).all():
        raise ArithmeticError('Nonfinite gate parameters.')
    cost,final = transfer(predict(),k,valid)
    now = risk_now()>0
    log.update(switched=int((final!=initial).sum()),met=int((cost<=1.e-10).sum()),
               inside=int(now.sum()),added=int((now&(before<=0)).sum()))
    return (c,w,V.detach().to(c)),log


MODES = {'control':('normal','arc'),'point':('pair','point'),'arc':('pair','arc')}


def restore(bank,x,folder):
    state = torch.load(OUT/folder/'route.pth',map_location='cpu',weights_only=True)
    result = {tag:bank[tag] for tag in ('base','normal','pair')}
    if state['sources']!={k:signature(m,x) for k,m in result.items()}:
        raise ValueError('Unexpected decoder or gate.')
    for tag,(source,mode) in MODES.items():
        result[tag] = attach(bank['base'],bank[source],state['params'][tag])
    result['smooth'] = calibrate(bank['base'],result['arc'],state['calibration'])
    return result


@torch.no_grad()
def run(cfg):
    if not cfg.train or cfg.sample or cfg.steps<1:
        raise ValueError('Require training runs and at least one update.')
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=False,parents=True)
    raw,_,x,scale,_,ds = inputs(cfg)
    base = build(raw,x,cfg.fit)['base'].double().eval().requires_grad_(False)
    unit = scale/math.sqrt(x.size(1))
    (_,paths), = tracks(cfg,x,ds)
    packed,cache = archive(base,paths,cfg.search,'train')
    bank = bank_for(cfg,base,x)
    buf = risk(base,packed,cache)
    params,rows = {},[]
    for tag,(source,mode) in MODES.items():
        gate,rec = fit(base,bank[source],packed,cache,buf,unit,cfg.steps,mode)
        rows.append(dict(tag=tag,**rec))
        print(rows[-1],flush=True)
        params[tag] = tuple(v.cpu() for v in gate)
    start = attach(base,bank['pair'],params['arc'])
    paths = [v.double() for v in paths]
    d = start.moe.experts[0].encoder(encode(start,packed[0][:2])).size(1)
    state,rec = adjust(base,start,paths,unit,d=d)
    stamp = {k:signature(bank[k],x) for k in ('base','normal','pair')}
    torch.save(dict(sources=stamp,params=params,calibration=tuple(q.cpu() for q in state)),
               folder/'route.pth')
    table(folder/'route.csv',rows)
    table(folder/'calibration.csv',[rec])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--search',required=True)
    p.add_argument('--inverse',required=True)
    p.add_argument('--steps',type=int,default=200)
    run(options_for(p))
