"""Repair both decoders at genuine changes of chart with all coordinates fixed."""
import argparse
import copy
import math

import torch

from arc_search import pack
from chart_boundary import locate
from connected_fit import inputs
from corridor_eval import restore
from coverage_probe import checkpoint
from learn import experts
from optimization import optimize
from pilot import OUT,save_state
from report import table
from scale_data import training
from segment_contact import brackets,subdivisions
from step_eval import arguments
from verify import encode


GATES = ('start','consistent','unordered')


@torch.no_grad()
def training_ties(net,data):
    def scores(x):
        return net.moe.gate(encode(net,x))
    values,vel = subdivisions(data,8)
    labels = torch.cat([scores(u).argmax(1) for u in values.flatten(0,1).split(1024)])
    pair,sub,stats = brackets(values,vel,labels.reshape(values.shape[:2]))
    p,v,ok,err = locate(scores,sub,pair,'hermite')
    if not ok.any() or err>1.e-8:
        raise ArithmeticError('Unresolved training switches.')
    stats.update(valid=int(ok.sum()),interrupted=int((~ok).sum()))
    return p[ok],v[ok],pair[ok],stats


def penalty(s,labels):
    """Both transition charts must include the decoded point, even with other rivals."""
    deficit = s.amax(1)-s.gather(1,labels).amin(1)
    return (deficit-.25).relu().mean()


def winners(s):
    member = s.amax(1,keepdim=True)-s<.5
    return .5*(s.softmax(1)+member/member.sum(1,keepdim=True))


def fit(net,x,obs,p,v,pair,unit,ts,repair,cfg,extra=None):
    net.requires_grad_(False)
    torch.manual_seed(cfg.seed)
    base,moe = net.autoencoder,net.moe
    teacher = copy.deepcopy(moe)
    rate = .0001
    params = [q for m in moe.experts for q in m.decoder.requires_grad_(True).parameters()]
    opt = torch.optim.Adam([dict(params=params,lr=x.new_tensor(rate))],capturable=x.is_cuda,fused=True)
    b = cfg.batch
    row = torch.arange(b,device=x.device)
    h = encode(net,obs)
    w = winners(moe.gate(h))
    # Unit-speed finite differences in the observed tangent direction, on both charts.
    v = v/v.norm(dim=1,keepdim=True).clamp_min(1.e-10)
    eps = .002/unit
    z = torch.stack([encode(net,r) for r in (p,p-eps*v,p+eps*v)],1)

    def step():
        opt.zero_grad(set_to_none=True)
        i = torch.randint(len(h),(b,),device=h.device)
        j = torch.randint(len(p),(b//2,),device=h.device)
        k = pair[j].flatten()
        t = ts+(.99-ts)*torch.rand((b,1),device=x.device)
        u = torch.randint(len(x),(b,),device=h.device)
        noisy = base.encode(t*x[u]+(1.-t)*torch.randn_like(x[u]),t)
        prob = moe.gate(noisy).softmax(1)
        pick = (prob.cumsum(1)<torch.rand((b,1),device=x.device)).sum(1).clamp_max(prob.size(1)-1)
        target = base.decode(experts(teacher,noisy)[0][row,pick])
        g = z[j].repeat_interleave(2,0)
        a,noise,mid,left,right = experts(moe,torch.cat([h[i],noisy,*g.unbind(1)]))[0].chunk(5)
        y = base.decode(a.flatten(0,1)).view(b,-1,x.size(1))
        yn,r,l,u = base.decode(torch.cat([noise[row,pick],mid[row,k],left[row,k],right[row,k]])).chunk(4)
        rec = ((y-obs[i,None]).square().sum(2)*w[i]).sum(1).mean()*unit**2
        distill = (yn-target).square().sum(1).mean()*unit**2
        position = (r-p[j].repeat_interleave(2,0)).square().sum(1).mean()*unit**2
        slope = ((u-l)/(2*eps)-v[j].repeat_interleave(2,0)).square().sum(1).mean()
        seam = penalty(moe.gate(encode(net,r)),pair[j].repeat_interleave(2,0))
        # Same draws and point/tangent objectives in both arms. Only re-entry differs.
        loss = rec+.1*distill+position+.02**2*slope+float(repair)*.02**2*seam
        if extra is not None:
            loss = loss+extra(h[i],y,obs[i],j)
        loss.backward()
        opt.step()
        return torch.stack([rec,distill,position,slope,seam]).detach()

    optimize(step,opt,[rate],cfg.steps,'repair' if repair else 'fit',every=1000,floor=.01)


def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    if cfg.batch%2:
        raise ValueError('Require an even batch.')
    base,_,x,scale,ts,_ = inputs(cfg)
    obs,_,data = pack([p.to(x.device,torch.double) for p in training(cfg,x,tracks_only=True)])
    unit = scale/math.sqrt(x.size(1))
    rows = []
    for mode in cfg.modes:
        state = checkpoint(OUT/cfg.models/mode/f'{cfg.name}.pth')
        net = restore(cfg,base,mode)
        p,v,pair,stats = training_ties(copy.deepcopy(net).double(),data)
        print(mode,stats,flush=True)
        rows.append(dict(tag=mode,**stats))
        for key in ('fit','repair'):
            model = copy.deepcopy(net)
            fit(model,x,obs.to(x),p.to(x),v.to(x),pair,unit,ts,key=='repair',cfg)
            for name,value in net.state_dict().items():
                if not (name.startswith('moe.experts.') and '.decoder.' in name):
                    if not torch.equal(value,model.state_dict()[name]):
                        raise ArithmeticError('Changed a frozen parameter.')
            name = mode+'_'+key
            folder = dest/name
            folder.mkdir()
            save_state(folder/f'{cfg.name}.pth',dict(state,model=model.state_dict(),
                       corridor=dict(mode=name,start=cfg.start,models=cfg.models,seed=cfg.seed,
                                     steps=cfg.steps,batch=cfg.batch)))
    table(dest/'ties.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--modes',nargs='+',default=GATES)
    run(arguments(parser=p))
