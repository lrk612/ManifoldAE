"""Compare a gate update with splitting only parents containing a training collision."""
import argparse
import copy
import math

import torch
from torch.nn import functional as F

from arc_access import alternatives
from arc_search import pack
from braid_fit import branch
from connected_fit import inputs
from corridor_eval import restore
from coverage_probe import checkpoint
from fiber_fit import Inverse,frozen
from handoff_bank import samples,settings
from handoff_split import MODES,PEAK,MaxRefined,clone,mapping,split
from optimization import optimize
from pact_decode import fit,training_ties
from pact_loss import exclusion,protect
from pact_members import membership
from pilot import OUT,save_state
from report import table
from scale_data import training
from step_eval import arguments
from verify import encode


def route(net,x,ts,h,err,paired,cost,cfg):
    """Same number of experts. A competitor must be accurate on the whole training arc."""
    net = copy.deepcopy(net).requires_grad_(False)
    teacher = copy.deepcopy(net.moe.gate)
    gate = net.moe.gate.requires_grad_(True)
    rate = .0005
    opt = torch.optim.Adam([dict(params=gate.parameters(),lr=x.new_tensor(rate))],
                           fused=True,capturable=x.is_cuda)
    torch.manual_seed(cfg.seed)
    def step():
        opt.zero_grad(set_to_none=True)
        i = torch.randint(len(h),(cfg.batch,),device=x.device)
        j = torch.randint(len(paired),(cfg.batch//4,),device=x.device)
        a = torch.randint(len(x),(cfg.batch,),device=x.device)
        t = ts+(.99-ts)*torch.rand((cfg.batch,1),device=x.device)
        noisy = net.autoencoder.encode(t*x[a]+(1.-t)*torch.randn_like(x[a]),t)
        clean,old = teacher(torch.cat([h[i],noisy])).chunk(2)
        s,v = gate(torch.cat([h[i],noisy])).chunk(2)
        loss = exclusion(gate(paired[j].flatten(0,2)).view_as(cost[j]),cost[j])
        keep = F.kl_div(s.log_softmax(1),clean.softmax(1),reduction='batchmean')
        noise = F.kl_div(v.log_softmax(1),old.softmax(1),reduction='batchmean')
        total = loss+keep+.25*noise+protect(s,err[i])
        total.backward()
        opt.step()
        return torch.stack([total,loss,keep,noise]).detach()
    optimize(step,opt,[rate],cfg.steps,'route',floor=.01)
    return net.requires_grad_(False)


def bundle(cfg,base):
    model = restore(cfg,base,cfg.parent).requires_grad_(False)
    raw = checkpoint(OUT/cfg.bank/'bank.pth')
    if (raw['start'],raw['name'],raw['models'],raw['parent'])!=(cfg.start,cfg.name,cfg.models,cfg.parent):
        raise ValueError('Incorrect root bank.')
    r = {k:v.to(cfg.device) for k,v in raw['roots'].items()}
    return model,r


def load(cfg,base,tag):
    mode = tag.split('_')[0]
    folder = getattr(cfg,'reference_fit',None) if mode in MODES else None
    if mode=='center':
        folder = getattr(cfg,'center_fit',None)
    raw = checkpoint(OUT/(folder or cfg.fit)/f'{tag}.pth')
    if (raw['start'],raw['models'],raw['parent'],raw['tag'])!=(cfg.start,cfg.models,cfg.parent,tag):
        raise ValueError('Incorrect source or parent.')
    state = raw['model']
    model = copy.deepcopy(base)
    if 'moe.gate.charts' in state:
        k,w,b = [state['moe.gate.'+a].to(cfg.device) for a in ('charts','weight','bias')]
        model = clone(model,k,w,b,peak=raw.get('peak',mode in PEAK))
        if 'moe.gate.gain' in state:
            model.moe.gate.register_buffer('gain',state['moe.gate.gain'].to(cfg.device))
        if 'moe.gate.width.mean' in state:
            from drift_width import Width
            model.moe.gate.width = Width(w.size(1),len(k),mode=='constant').to(cfg.device)
    model.load_state_dict(state)
    return model.eval().requires_grad_(False)


class Repair(Inverse):
    @torch.no_grad()
    def __init__(self,net,obs,p,pair,unit,cfg,roots):
        super().__init__(net,obs,p,pair,unit,cfg,'guard')
        self.target = roots.flatten(0,1)
        self.h = encode(net,self.target)
        self.label = net.moe.gate(self.h).argmax(1)
        self.draw = torch.randint(len(self.h),(cfg.steps+8,cfg.batch),
                                  generator=torch.Generator().manual_seed(cfg.seed+387)).to(obs.device)
        self.unit = unit

    def __call__(self,h,y,target,j):
        i = self.draw.index_select(0,self.step)[0]
        rec = branch(self.net,self.h[i],self.label[i])
        return super().__call__(h,y,target,j)+(rec-self.target[i]).square().sum(1).mean()*self.unit**2


@torch.no_grad()
def audit(base,model,x,mode):
    h = encode(base,x)
    ref = base.moe.gate(h)
    raw = model.moe.gate(h)
    old,s = ref.softmax(1),raw.softmax(1)
    parent = mapping(model)
    restored = torch.zeros_like(old).scatter_add_(1,parent.expand(len(x),-1),s)
    gap = float((restored-old).abs().max())
    if isinstance(model.moe.gate,MaxRefined):
        maxima = torch.full_like(ref,-torch.inf).scatter_reduce_(
            1,parent.expand_as(raw),raw,reduce='amax')
        torch.testing.assert_close(maxima,ref,rtol=0,atol=0)
    elif mode!='route':
        torch.testing.assert_close(restored,old,atol=1.e-5,rtol=1.e-5)
    return dict(tag=mode,K=len(parent),active=len(s.argmax(1).unique()),weight_gap=gap,
                changed_parent=int((parent[s.argmax(1)]!=old.argmax(1)).sum()))


def run(cfg,splitter=None):
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    base,_,x,scale,ts,_ = inputs(cfg)
    unit = scale/math.sqrt(x.size(1))
    parent,r = bundle(cfg,base)
    obs,ids,data = pack([p.to(x.device,torch.double) for p in training(cfg,x,tracks_only=True)])
    origin = copy.deepcopy(parent).double()
    q = samples(data,r)
    torch.testing.assert_close((q[:,0,0]-q[:,1,0]).norm(dim=1)*unit,r['gap'])
    h = encode(origin,obs)
    feat = torch.cat([encode(origin,b) for b in q.flatten(0,2).split(1024)]).view(*q.shape[:3],-1)
    planes,log = [],[]
    for mode in cfg.modes:
        if mode=='base':
            model = copy.deepcopy(parent)
        elif mode=='route':
            cost = alternatives(origin,q.flatten(0,1),unit)[1].view(*q.shape[:3],-1)
            err = membership(origin,obs,unit)[1]
            model = route(parent,x,ts,h.float(),err.float(),feat.float(),cost.float(),cfg)
        elif splitter is not None:
            model,records = splitter(origin,h,ids,feat[:,:,0],r['k'],mode,data)
            model.float()
            planes.extend(records)
        else:
            model,records = split(origin,h,ids,feat[:,:,0],r['k'],mode)
            model.float()
            planes.extend(records)
        def save(tag):
            save_state(dest/f'{tag}.pth',dict(model=model.state_dict(),start=cfg.start,tag=tag,
                       parent=cfg.parent,models=cfg.models,bank=cfg.bank,seed=cfg.seed,steps=cfg.steps,
                       peak=isinstance(model.moe.gate,MaxRefined)))
        save(mode)
        start = copy.deepcopy(model)
        row = audit(parent,model,obs.float(),mode)
        p,v,pair,stats = training_ties(copy.deepcopy(model).double(),data)
        log.append(dict(row,**stats))
        print(log[-1],flush=True)
        extra = Repair(model,obs.float(),p.float(),pair,unit,cfg,q[:,:,0].float())
        fit(model,x,obs.float(),p.float(),v.float(),pair,unit,ts,True,cfg,extra=extra)
        frozen(start,model)
        save(mode+'_fit')
    table(dest/'training.csv',log)
    if planes:
        table(dest/'planes.csv',planes)


if __name__=='__main__':
    p = settings(argparse.ArgumentParser(description=__doc__))
    p.add_argument('--bank',required=True)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--modes',nargs='+',default=MODES,choices=MODES+PEAK)
    run(arguments(parser=p))
