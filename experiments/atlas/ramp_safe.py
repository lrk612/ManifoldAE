"""Protect the tail of chart errors and regularize the differential of chart round trips."""
import argparse
import copy
import math

import torch

from arc_search import pack
from connected_fit import inputs
from corridor_eval import restore
from coverage_probe import checkpoint
from pact_decode import fit,training_ties
from pact_readout import check
from pilot import OUT,save_state
from report import table
from scale_data import training
from step_eval import arguments
from verify import encode


MODES = ('repair','tail','cycle','both')
BAND = ('repair','tie','band')


def tail_loss(score,y,target,unit):
    # Every active chart must reconstruct, even the lower-probability one.
    active = score.amax(1,keepdim=True)-score<.5
    worst = ((y-target[:,None]).norm(dim=2)*unit).masked_fill(~active,0).amax(1)
    top = worst.topk(max(1,len(target)//32)).values
    return (top-.025).relu().square().mean()


def apply_chart(net,kind,v,k):
    layers = [getattr(e,kind) for e in net.moe.experts]
    for i in (0,2):
        w = torch.stack([e[i].weight for e in layers])
        b = torch.stack([e[i].bias for e in layers])
        v = torch.bmm(w[k],v.unsqueeze(-1)).squeeze(-1)+b[k]
        if i==0:
            v = layers[0][1](v)
    return v


def cycle_error(net,z,i,j,step,eye):
    """Both transitions use actual decoded observations, including the return leg."""
    n,d = z.shape
    def transition(u,a,b):
        y = net.autoencoder.decode(apply_chart(net,'decoder',u,a))
        return apply_chart(net,'encoder',encode(net,y),b)
    v = z[:,None,:]+step[:,None,None]*eye[None,:,:]
    a,b = i.repeat_interleave(2*d),j.repeat_interleave(2*d)
    w = transition(v.flatten(0,1),a,b)
    back = transition(w,b,a).view(n,2*d,d)
    plus,minus = back.chunk(2,1)
    diff = (plus-minus)/(2*step[:,None,None])
    return (diff-eye[:d]).square().sum((1,2))/d


class Extra:
    @torch.no_grad()
    def __init__(self,net,p,pair,unit,mode):
        self.net,self.unit,self.mode = net,unit,mode
        self.pair = pair
        h = encode(net,p)
        k = pair.flatten()
        self.z = apply_chart(net,'encoder',h.repeat_interleave(2,0),k).view(len(p),2,-1)
        d = self.z.size(-1)
        eye = torch.eye(d,device=h.device,dtype=h.dtype)
        self.basis = torch.cat([eye,-eye])
        # A common increment in each chart, normalized by its typical latent radius.
        r = self.z.square().sum(2).flatten()
        sums = r.new_zeros(net.moe.n_experts).scatter_add_(0,k,r)
        sizes = r.new_zeros(len(sums)).scatter_add_(0,k,torch.ones_like(r))
        self.step = .002*(sums/sizes.clamp_min(1)).sqrt().clamp_min(1.e-3)

    def __call__(self,h,y,target,idx):
        loss = 0.
        if self.mode in ('tail','both'):
            loss = .25*tail_loss(self.net.moe.gate(h),y,target,self.unit)
        if self.mode in ('cycle','both'):
            k = self.pair[idx]
            i,j = k.flatten(),k.flip(1).flatten()
            e = cycle_error(self.net,self.z[idx].flatten(0,1),i,j,self.step[i],self.basis)
            loss = loss+.02**2*torch.log1p(e).mean()
        return loss


def train(net,x,obs,p,v,pair,unit,ts,mode,cfg):
    if mode not in MODES+BAND:
        raise ValueError('Unknown arm.')
    model = copy.deepcopy(net)
    p = p.to(x)
    extra = None if mode=='repair' else Extra(model,p,pair,unit,mode)
    if mode in ('tie','band'):
        from ramp_band import GateMatch
        match = GateMatch(model,obs.to(x),p,pair,mode,cfg)
        extra.mode = 'cycle'
        cycle = extra
        def extra(h,y,target,idx):
            return cycle(h,y,target,idx)+.02**2*match()
    fit(model,x,obs.to(x),p,v.to(x),pair,unit,ts,True,cfg,extra=extra)
    check(net,model)
    return model


def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    base,_,x,scale,ts,_ = inputs(cfg)
    obs,_,data = pack([p.to(x.device,torch.double) for p in training(cfg,x,tracks_only=True)])
    unit = scale/math.sqrt(x.size(1))
    net = restore(cfg,base,'unordered')
    state = checkpoint(OUT/cfg.models/'unordered'/f'{cfg.name}.pth')
    p,v,pair,stats = training_ties(copy.deepcopy(net).double(),data)
    table(dest/'ties.csv',[stats])
    for mode in (BAND if cfg.band else MODES):
        print(mode,flush=True)
        model = train(net,x,obs,p,v,pair,unit,ts,mode,cfg)
        if mode=='repair':
            ref = checkpoint(OUT/cfg.reference/'unordered_repair'/f'{cfg.name}.pth')['model']
            print('max checkpoint difference',max(float((u.cpu()-ref[k].cpu()).abs().max())
                  for k,u in model.state_dict().items()),flush=True)
        folder = dest/mode
        folder.mkdir()
        save_state(folder/f'{cfg.name}.pth',dict(state,model=model.state_dict(),
                   corridor=dict(mode=mode,start=cfg.start,models=cfg.models,
                                 seed=cfg.seed,steps=cfg.steps,batch=cfg.batch)))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--band',action='store_true')
    p.add_argument('--models',required=True)
    p.add_argument('--reference',required=True)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--batch',type=int,default=128)
    run(arguments(parser=p))
