"""Same-point consistency of adjacent charts and a paired zero-weight control."""
import argparse
import copy
import torch

from pilot import OUT, load, prepare, save_state, neighbors, SYSTEMS
from pde_transfer import encode
from learn import experts
from optimization import optimize


def fit(net,x,ts,cfg):
    torch.manual_seed(cfg.seed)
    net.requires_grad_(False)
    moe,base = net.moe,net.autoencoder
    h = encode(base,x)
    scores = moe.gate(h)
    gap = scores.amax(1,keepdim=True)-scores
    mask = (2-gap/2).clamp(0,1)
    close = (gap<2.5)
    pos,other = torch.where(close & (scores.argmax(1,keepdim=True)!=torch.arange(
        scores.shape[1],device=x.device)))
    if not len(pos):
        raise ValueError('No chart overlaps in the training data.')
    size = cfg.batch
    row = torch.arange(size,device=x.device)
    adj = neighbors(x,40)
    owner = scores.argmax(1)
    scale = (x-x.mean(0)).square().sum(1).mean()
    # Neither gate nor shared backbone can reduce the loss by moving a seam.
    teacher = copy.deepcopy(moe)
    moe.experts.requires_grad_(True)
    lr = .00025
    opt = torch.optim.Adam(moe.experts.parameters(),lr=x.new_tensor(lr),fused=True,capturable=x.is_cuda)

    def step():
        opt.zero_grad(set_to_none=True)
        q = torch.randint(len(pos),(size,),device=x.device)
        i = pos[q]
        j = adj[i,torch.randint(adj.shape[1],(size,),device=x.device)]
        a,b = owner[i],other[q]
        u = torch.randint(len(x),(size,),device=x.device)
        ids = torch.cat((i,j,u))
        t = (ts+(.99-ts)*torch.rand((size,1),device=x.device))
        xt = t*x[u]+(1-t)*torch.randn_like(x[u])
        ht = base.encode(xt,t)
        f,_ = experts(moe,torch.cat([h[ids],ht]))
        y = base.decode(f[:3*size].flatten(0,1)).unflatten(0,(3*size,scores.shape[1]))
        err = y-x[ids,None]
        clean = (err.square().sum(-1)*mask[ids]).sum(1).mean()/scale
        w = scores[ids].softmax(1)
        mixed = base.decode((f[:3*size]*w[...,None]).sum(1))
        soft = (mixed-x[ids]).square().sum(-1).mean()/scale
        # Measure agreement in observation space for two decodings of the same point.
        r,s,_ = err.chunk(3)
        current = r[row,a]-r[row,b]
        near = s[row,a]-s[row,b]
        agree = current.square().sum(-1).mean()/scale
        common = torch.minimum(mask[j,a],mask[j,b])
        distance = (x[i]-x[j]).square().sum(-1).clamp_min(1.e-5*scale)
        slope = ((current-near).square().sum(-1)*common/distance).mean()
        actual = f[-size:]
        original,_ = experts(teacher,ht)
        p = teacher.gate(ht).softmax(1)
        denoise = ((base.decode(actual.flatten(0,1))-base.decode(original.flatten(0,1)))
                   .view(size,-1,x.shape[1]).square().sum(-1)*p).sum(1).mean()/scale
        loss = clean+.5*soft+.1*denoise+cfg.strength*(agree+.002*slope)
        loss.backward()
        opt.step()
        return torch.stack((clean,soft,denoise,agree,slope)).detach()

    optimize(step,opt,[lr],cfg.steps,'agreement',every=500,floor=.01)


def train(name,cfg):
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=True,parents=True)
    dest = folder/f'{name}.pth'
    if dest.exists():
        raise FileExistsError(dest)
    ck = torch.load(OUT/cfg.init/f'{name}.pth',map_location='cpu',weights_only=True)
    seed = ck.get('data_seed',1)
    net = load(name,cfg.init,cfg.device)
    _,x,_,ts,_ = prepare(name,seed)
    fit(net,x.to(cfg.device),ts,cfg)
    ck['model'] = net.state_dict()
    ck['agreement'] = vars(cfg)
    save_state(dest,ck)
    if cfg.adapter:
        adapter = torch.load(OUT/cfg.adapter/f'{name}.pth',map_location='cpu',weights_only=True)
        if adapter['source']!=cfg.init:
            raise ValueError('Calibrator and initial model differ.')
        adapter['source'] = cfg.tag
        dest = OUT/(cfg.tag+'_cal')/f'{name}.pth'
        dest.parent.mkdir(exist_ok=True,parents=True)
        save_state(dest,adapter)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('init')
    p.add_argument('names',nargs='+',choices=SYSTEMS)
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--strength',type=float,default=3.)
    p.add_argument('--device',default='cuda')
    p.add_argument('--adapter')
    cfg=p.parse_args()
    torch.set_num_threads(1)
    for name in cfg.names:
        train(name,cfg)
