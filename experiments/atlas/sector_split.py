"""Give charts with severe training conflicts a second d-dimensional expert."""
import argparse
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn

from cross_derivative import feature
from join_train import fit,location,network
from optimization import optimize
from pilot import OUT,SHAPES,prepare,save_state
from report import table
from sector_train import matrices

ARMS = ('continue','spatial','residual')


class BranchGate(nn.Module):
    """A trainable binary decision per selected expert, without moving parent maxima."""
    def __init__(self,original,k,parents):
        super().__init__()
        self.original = original
        self.k = k
        self.register_buffer('parents',torch.tensor([*range(k),*parents],dtype=torch.long))
        self.register_buffer('center',torch.zeros(64))
        self.register_buffer('scale',torch.ones(64))
        self.head = nn.Sequential(nn.Linear(64,64),nn.Softplus(beta=6.),nn.Linear(64,len(parents)))

    def split(self,h):
        return self.head((h-self.center)/self.scale)

    def forward(self,h):
        score = self.original(h)
        branch = self.split(h)
        selected = self.parents[self.k:]
        first = score.index_add(1,selected,-branch.relu())
        second = score[:,selected]-(-branch).relu()
        return torch.cat((first,second),1)


def expand(net,selected):
    if not selected:
        return
    moe = net.moe
    k = len(moe.experts)
    if len(set(selected))!=len(selected) or not all(0<=i<k for i in selected):
        raise ValueError('Invalid parent experts')
    for j in selected:
        moe.experts.append(deepcopy(moe.experts[j]))
    moe.n_experts = len(moe.experts)
    moe.gate = BranchGate(moe.gate,k,selected).to(next(net.parameters()))


def conflicts(x,y,scale,retained=0.):
    # At least one endpoint has error above .05 (1-retained) R.
    if not 0<=retained<1:
        raise ValueError(retained)
    q,_,c = matrices(x,y)
    return torch.triu((q>.01*scale)&(q+c<=retained*q),diagonal=1).nonzero().T


@torch.no_grad()
def targets(net,x,*,fallback=0.):
    h = feature(net,x)
    logits = net.moe.gate(h)
    mask = logits>logits.amax(1,keepdim=True)-.5
    scale = (x-x.mean(0)).square().sum(1).mean()
    records,teachers = [],{}
    for j,expert in enumerate(net.moe.experts):
        idx = mask[:,j].nonzero().flatten()
        p = x[idx]
        y = net.autoencoder.decode(expert(h[idx])[0])
        a,b = conflicts(p,y,scale)
        row = dict(expert=j,points=len(idx),conflicts=len(a))
        records.append(row)
        if fallback and not len(a):
            a,b = conflicts(p,y,scale,fallback)
            row['extra'] = len(a)
        if not len(a):
            continue
        def axis(t):
            # Fix the sign by the largest absolute projection, independently of row order.
            direction = torch.linalg.eigh(t.double().T@t.double()).eigenvectors[:,-1].to(t)
            return direction
        r = (p-y)/scale.sqrt()
        err = r@axis(p[a]-p[b])
        err = err*err[err.abs().argmax()].sign()
        spatial = (p-p.mean(0))@axis(p-p.mean(0))
        spatial = spatial*spatial[spatial.abs().argmax()].sign()
        spatial = (spatial-spatial.median())/spatial.square().mean().sqrt().clamp_min(1.e-6)
        teachers[j] = (idx,dict(residual=2*torch.tanh((err-.025)/.015),
                                spatial=2*torch.tanh(2*spatial)))
    return h,teachers,records


def teach(net,h,targets,arm,seed):
    if not targets:
        return
    torch.manual_seed(seed)
    expand(net,list(targets))
    gate = net.moe.gate
    gate.center.copy_(h.mean(0))
    gate.scale.copy_(h.std(0).clamp_min(1.e-5))
    label = h.new_zeros(len(h),len(targets))
    weight = torch.zeros_like(label)
    for i,(idx,values) in enumerate(targets.values()):
        t = values[arm]
        label[idx,i] = t
        # Approximate equal mass for each side, without expanding the sample pool.
        freq = (t>0).float().mean()
        weight[idx,i] = .5/torch.where(t>0,freq,1-freq).clamp_min(.01)
    lr = .003
    opt = torch.optim.Adam(gate.head.parameters(),lr=h.new_tensor(lr),fused=h.is_cuda,capturable=h.is_cuda)
    def step():
        opt.zero_grad(set_to_none=True)
        i = torch.randint(len(h),(256,),device=h.device)
        loss = ((gate.split(h[i])-label[i]).square()*weight[i]).mean()
        loss.backward()
        opt.step()
        return loss.detach()
    optimize(step,opt,[lr],2000,arm)
    net.requires_grad_(False)


def load_model(source,seed,arm,device='cpu',clean=False):
    if clean:
        from pilot import load
        net = load('lorenz',f'joinClean/difference/s{seed}',device).requires_grad_(False)
    else:
        net = network('joinSplit','lorenz',seed,'difference',device)
    if arm=='difference':
        return net
    state = torch.load(location(source,'lorenz',seed,arm),map_location=device,weights_only=True)
    if state['arm']!=arm or state['seed']!=seed or state.get('clean',False)!=clean:
        raise ValueError('Mismatched split')
    expand(net,state['parents'])
    net.load_state_dict(state['model'])
    return net.eval().requires_grad_(False)


def train(tag,seed,arm,device,clean=False):
    dest = location(tag,'lorenz',seed,arm)
    if dest.exists():
        raise FileExistsError(dest)
    net = load_model(tag,seed,'difference',device,clean)
    x = prepare('lorenz',1)[1].to(device).contiguous()
    h,labels,records = targets(net,x)
    parents = list(labels) if arm!='continue' else []
    if parents:
        teach(net,h,labels,arm,seed)
    info = fit(net,x,seed,'difference')
    dest.parent.mkdir(exist_ok=True,parents=True)
    save_state(dest,dict(seed=seed,arm=arm,model=net.state_dict(),parents=parents,clean=clean))
    load_model(tag,seed,arm,clean=clean)
    summary = dict(seed=seed,arm=arm,k=net.moe.n_experts,parameters=sum(p.numel() for p in net.parameters()),
                   splits=len(parents),**info)
    table(OUT/tag/f'lorenz_{seed}_{arm}_split_train.csv',[summary])
    table(OUT/tag/f'lorenz_{seed}_{arm}_select.csv',[dict(seed=seed,arm=arm,**r) for r in records])


def screen(tag,data,device):
    from join_ks import models,inputs
    stats = []
    for name in (*SHAPES,'ks'):
        for seed in ((11,17,23) if name=='ks' else (11,17,23,29)):
            if name=='ks':
                net = next(r[1] for r in models('joinKS',data,seed,'diffusion',device,
                                                extra='joinKSExtra') if r[0]=='difference')
                x = inputs(data)[0]
            else:
                net = network('joinDiff',name,seed,'difference',device)
                x = prepare(name,net.data_seed)[1]
            _,_,rows = targets(net,x.to(device).contiguous())
            stats.extend(dict(name=name,seed=seed,**r) for r in rows)
    out = OUT/tag/'screen.csv'
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    table(out,stats)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('--device',default='cuda')
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--arm',choices=ARMS)
    mode.add_argument('--screen',type=Path)
    p.add_argument('--seed',type=int)
    p.add_argument('--clean',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.screen:
        screen(args.tag,args.screen,args.device)
    else:
        train(args.tag,args.seed,args.arm,args.device,args.clean)
