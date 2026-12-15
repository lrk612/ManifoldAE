"""Learn positive child penalties from training transitions without moving the cut."""
import argparse
import copy

import torch
from torch import nn

from arc_search import pack,positions
from chart_boundary import branches
from connected_fit import inputs
from handoff_bank import settings
from handoff_fit import audit,bundle,load
from handoff_margins import margins
from handoff_split import mapping
from optimization import optimize
from pact_decode import training_ties
from pilot import OUT,save_state
from report import table
from scale_data import training
from step_eval import arguments
from verify import encode


MODES = ('constant','returnonly','adaptive','expand')


class Width(nn.Module):
    def __init__(self,n,k,constant=False):
        super().__init__()
        self.register_buffer('mean',torch.zeros(n))
        self.register_buffer('scale',torch.ones(n))
        if constant:
            self.bias = nn.Parameter(torch.zeros(k))
        else:
            self.head = nn.Sequential(nn.Linear(n,64),nn.SiLU(),nn.Linear(64,k))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def forward(self,h):
        if hasattr(self,'bias'):
            score = self.bias.expand(len(h),-1)
        else:
            score = self.head((h-self.mean)/self.scale)
        return .025+1.95*score.sigmoid()


def requests(net,data,roots,labels,unit):
    """Upper bounds keep both children at a landing. Lower bounds keep exclusions."""
    p,_,pair,_ = training_ties(net,data)
    y = branches(net,p,pair).flatten(0,1)
    good = (y-p.repeat_interleave(2,0)).norm(dim=1)*unit<=.05
    d,v = margins(net,y)
    targets = pair.repeat_interleave(2,0)
    room = .5-d.gather(1,targets)
    amount = v.gather(1,targets)
    parent = mapping(net)
    gate = net.moe.gate
    index = parent.new_full((len(parent),),-1)
    index[gate.charts] = torch.arange(len(gate.charts),device=y.device)
    row,col = torch.where(good[:,None]&(room>0).all(1,keepdim=True)&(amount>1.e-7))
    k = index[parent[targets[row,col]]]
    upper = .9*room[row,col]/amount[row,col]
    x = roots.flatten(0,1)
    d,v = margins(net,x)
    u = torch.arange(len(x),device=x.device)
    ref = labels.repeat_interleave(2)
    j = index[ref]
    extra = net.moe.n_experts-len(gate.charts)+j
    cost = torch.maximum(v[u,ref],v[u,extra])
    lower = 1.05*(.5-d[u,ref])/cost.clamp_min(1.e-7)
    if not len(k) or min(int(k.min()),int(j.min()))<0 or not (lower>0).all():
        raise ValueError('Missing training constraints or incorrect chart indices.')
    return (encode(net,y[row]).float(),k,upper.float()),(encode(net,x).float(),j,lower.float())


def targets(value,upper):
    # Compare with a feasible margin even if a particular return cannot be rescued.
    if upper:
        return value.clamp(.03,1.97).log()
    return value.clamp(.03,1.8).log()


def fit(h,up,low,n,mode,cfg):
    torch.manual_seed(cfg.seed)
    model = Width(h.size(1),n,mode=='constant').to(h.device)
    model.mean.copy_(h.mean(0))
    model.scale.copy_(h.std(0).clamp_min(1.e-3))
    lr = .004
    opt = torch.optim.Adam([dict(params=model.parameters(),lr=h.new_tensor(lr))],
                           fused=True,capturable=h.is_cuda)
    a,b = targets(up[2],True),targets(low[2],False)
    if mode!='expand':
        b = b.clamp_max(0)
    def draw(x):
        return torch.randint(len(x),(cfg.batch,),device=x.device)
    def step():
        opt.zero_grad(set_to_none=True)
        i,j,k = draw(h),draw(a),draw(b)
        reg,left,right = model(torch.cat([h[i],up[0][j],low[0][k]])).log().chunk(3)
        out = (left.gather(1,up[1][j,None])[:,0]-a[j]).relu().square().mean()
        keep = (b[k]-right.gather(1,low[1][k,None])[:,0]).relu().square().mean()
        prior = reg.square().mean()
        loss = out+(0. if mode=='returnonly' else 4.)*keep+.05*prior
        loss.backward()
        opt.step()
        return torch.stack([loss,out,keep,prior]).detach()
    optimize(step,opt,[lr],cfg.steps,mode)
    return model.eval().requires_grad_(False)


def train(cfg):
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=False,parents=True)
    with torch.no_grad():
        base,_,x,scale,_,_ = inputs(cfg)
        origin,r = bundle(cfg,base)
        start = load(cfg,base,'center')
        trained = load(cfg,base,'center_fit')
        net = copy.deepcopy(trained).double()
        obs,_,data = pack([p.to(x.device,torch.double) for p in training(cfg,x,tracks_only=True)])
        q = positions(data,r['pair'],r['t']).view(len(r['k']),2,-1)
        up,low = requests(net,data,q,r['k'],scale/x.size(1)**.5)
        h = encode(net,obs).float()
    rows = []
    for mode in cfg.modes:
        head = fit(h,up,low,len(net.moe.gate.charts),mode,cfg)
        for tag,source in [(mode,start),(mode+'_fit',trained)]:
            model = copy.deepcopy(source)
            model.moe.gate.width = head
            save_state(folder/f'{tag}.pth',dict(model=model.state_dict(),tag=tag,peak=True,
                       start=cfg.start,parent=cfg.parent,models=cfg.models,bank=cfg.bank,
                       steps=cfg.steps,seed=cfg.seed))
        def values(batch):
            return head(batch[0]).gather(1,batch[1][:,None])[:,0]
        keep = low[2]<=1
        row = audit(origin,model,obs.float(),mode)
        row.update(upper=len(up[1]),lower=len(low[1]),parameters=sum(p.numel() for p in head.parameters()),
                   exits_before=int((up[2]<=.9).sum()),exits_after=int((.9*values(up)>=up[2]).sum()),
                   protected=int(keep.sum()),violations=int((keep&(values(low)<low[2])).sum()))
        rows.append(row)
        print(row,flush=True)
    table(folder/'width.csv',rows)


if __name__=='__main__':
    p = settings(argparse.ArgumentParser(description=__doc__))
    p.add_argument('--bank',required=True)
    p.add_argument('--fit',required=True)
    p.add_argument('--batch',type=int,default=256)
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--modes',nargs='+',default=MODES,choices=MODES)
    train(arguments(parser=p))
