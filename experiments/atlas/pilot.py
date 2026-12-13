"""Fine-tune locally overlapping charts. Only observations and d are given to the learner."""
from pathlib import Path
import argparse
import copy
import sys
import time

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / 'out'
sys.path.insert(0, str(ROOT))
from core.model import MoE_BottleneckNet
from core.run import save_state
from manifolds.run import prepare, SYSTEMS

SHAPES = ('circle','sphere','torus','mobius','klein')


def baseline(name, device):
    d = SYSTEMS[name][0]
    model = MoE_BottleneckNet(64, intrinsic_dim=d, n_experts=2*d)
    path = ROOT/'log'/name/'x64_z64/seed1/MoE/model.pth'
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return model.eval().to(device)


def smooth(net, beta):
    if beta:
        for idx,m in net.named_children():
            if isinstance(m,nn.ReLU):
                setattr(net, idx, nn.Softplus(beta=beta))
            else:
                smooth(m,beta)
    return net


def predicted(net,x,t):
    h=net.autoencoder.encode(x,t)
    out,gate=net.moe.expert_outputs(h)
    rec=net.autoencoder.decode(out.flatten(0,1)).unflatten(0,gate.shape)
    return rec,gate


def neighbors(x, k):
    j = cKDTree(x.cpu().numpy()).query(x.cpu().numpy(), k=k+1)[1][:,1:]
    return torch.as_tensor(j,device=x.device,dtype=torch.long)


def train(name,cfg):
    dest=OUT/cfg.tag/f'{name}.pth'
    if dest.exists():
        return
    dest.parent.mkdir(exist_ok=True,parents=True)
    start=time.time()
    torch.manual_seed(1)
    _,x,_,ts,_=prepare(name,1)
    x=x.cuda().contiguous()
    scale=(x-x.mean(0)).square().sum(1).mean()
    d=SYSTEMS[name][0]
    model=baseline(name,x.device)
    teacher=copy.deepcopy(model).requires_grad_(False)
    smooth(model,cfg.beta)
    base=model.autoencoder
    base.requires_grad_(False)
    model.moe.gate.requires_grad_(False)
    if cfg.decoder:
        base.decoder.requires_grad_(True)
    nbr=neighbors(x, cfg.k)
    with torch.no_grad():
        h=base.encode(.99*x,x.new_full((len(x),1),.99))
        gate=model.moe.gate(h).softmax(1)
        own=F.one_hot(gate.argmax(1),2*d).float()
        # Expand each region into a collar using the data neighbourhood.
        adv=own[nbr].mean(1)
        mask=torch.maximum(own,(adv*4).clamp_max(1)*cfg.overlap)
        print('REGIONS',name,own.sum(0).tolist(),mask.sum(0).tolist(),flush=True)

    params=[{'params':model.moe.experts.parameters(),'lr':torch.tensor(.0004,device=x.device)}]
    if cfg.decoder:
        params.append({'params':base.decoder.parameters(),'lr':torch.tensor(.0001,device=x.device)})
    opt=torch.optim.Adam(params,fused=True,capturable=True)
    size=256
    torch.manual_seed(831)
    def step():
        opt.zero_grad(set_to_none=True)
        i=torch.randint(len(x),(size,),device=x.device)
        j=nbr[i,torch.randint(nbr.shape[1],(size,),device=x.device)]
        ids=torch.cat((i,j))
        f,g=model.moe.expert_outputs(h[ids])
        y=base.decode(f.flatten(0,1)).unflatten(0,g.shape)
        diff=y-x[ids,None]
        w=mask[ids]
        clean=(diff.square().sum(-1)*w).sum(1).mean()/scale
        delta=(x[i]-x[j]).square().sum(-1).clamp_min(.00001*scale)
        a,b=diff.chunk(2)
        # Secants measure the derivative of each reconstruction along the sampled manifold.
        secant=(((a-b).square().sum(-1)/delta[:,None])*torch.minimum(*w.chunk(2))).sum(1).mean()
        # Preserve the old diffusion predictions away from the clean surface.
        t=ts+(.99-ts)*torch.rand((size,1),device=x.device)
        noisy=t*x[i]+(1-t)*torch.randn_like(x[i])
        with torch.no_grad():
            old,p=predicted(teacher,noisy,t)
        pred,_=predicted(model,noisy,t)
        anchor=((old-pred).square().sum(-1)*p).sum(1).mean()/scale
        loss=clean+cfg.secant*secant+cfg.anchor*anchor
        loss.backward()
        opt.step()
        return torch.stack([clean,secant,anchor]).detach()

    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            step()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            parts=step()
        for idx in range(5,cfg.steps):
            if idx%50==0:
                f=.05+.95*(.5+.5*np.cos(np.pi*idx/cfg.steps))
                for pg,lr in zip(opt.param_groups,[.0004,.0001]):
                    pg['lr'].fill_(f*lr)
            graph.replay()
            if (idx+1)%500==0:
                print('STEP',name,idx+1,parts.tolist(),round(time.time()-start,1),flush=True)
        if not torch.isfinite(parts).all():
            raise FloatingPointError(name)
    torch.cuda.current_stream().wait_stream(stream)
    save_state(dest,{'model':model.state_dict(),'args':vars(cfg)})
    print('DONE',name,round(time.time()-start,1),flush=True)


def load(name,tag,device='cpu'):
    if tag=='base':
        return baseline(name,device)
    ck=torch.load(OUT/tag/f'{name}.pth',map_location=device,weights_only=True)
    if 'adapter' in ck:
        from noise import attach
        net = attach(load(name,ck['source'],device),ck['adapter'],device)
        net.switch_time = ck.get('ts')
        return net
    k=ck['model']['moe.gate.expert_embeddings'].shape[0]
    net=MoE_BottleneckNet(64,intrinsic_dim=SYSTEMS[name][0],n_experts=k).to(device)
    net.load_state_dict(ck['model'])
    net.data_seed=ck.get('data_seed',1)
    smooth(net.moe,ck['args'].get('local_beta',ck['args']['beta']))
    smooth(net.autoencoder,ck['args']['beta'])
    return net.eval()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('names',nargs='+',choices=SYSTEMS)
    parser.add_argument('--steps',type=int,default=3000)
    parser.add_argument('--k',type=int,default=12)
    parser.add_argument('--beta',type=float,default=60.)
    parser.add_argument('--overlap',type=float,default=1.)
    parser.add_argument('--secant',type=float,default=.005)
    parser.add_argument('--anchor',type=float,default=.1)
    parser.add_argument('--decoder',action='store_true')
    cfg=parser.parse_args()
    print(cfg,flush=True)
    for shape in cfg.names:
        train(shape,cfg)
