"""Fit a time-dependent encoder correction without changing any clean chart."""
import argparse
import torch
from torch import nn

from pilot import OUT, SYSTEMS, load, prepare, save_state
from learn import experts
from optimization import optimize


def posterior(x, t, pool, norms):
    # Exact conditional mean of the empirical training distribution under Gaussian noise.
    logits = (x@pool.T - .5*t*norms) * (t/(1.-t).square())
    return logits.softmax(1)@pool


@torch.no_grad()
def local_time(net,x,ts):
    """Require the noise-to-signal ratio to fit inside a typical chart in d directions."""
    h = net.autoencoder.encode(.99*x,x.new_full((len(x),1),.99))
    ids = net.moe.gate(h).argmax(1)
    d = net.moe.experts[0].encoder[-1].out_features
    scales = []
    for k in ids.unique():
        block = x[ids==k]
        if len(block)>d:
            s = torch.linalg.svdvals(block-block.mean(0))
            scales.append(s[d-1]/(len(block)-1)**.5)
    if not scales:
        raise ValueError('No chart contains sufficient points')
    return max(ts,1./(1.+torch.stack(scales).median().item()))


class NoiseEncoder(nn.Module):
    def __init__(self, n, width=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n+1,width),nn.SiLU(),
                                 nn.Linear(width,width),nn.SiLU(),nn.Linear(width,64))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,x,t):
        return (.99-t)*self.net(torch.cat([x,t],1))


class Corrected(nn.Module):
    def __init__(self, model, adapter):
        super().__init__()
        self.backbone = model.autoencoder
        self.adapter = adapter

    def encode(self,x,t):
        return self.backbone.encode(x,t)+self.adapter(x,t)

    def decode(self,h):
        return self.backbone.decode(h)

    def forward(self,x,t):
        return self.decode(self.encode(x,t))


def fit(model, adapter, x, ts, cfg, routing=None):
    params = [{'params':adapter.parameters(),'lr':x.new_tensor(.002)}]
    opt = torch.optim.Adam(params,fused=True,capturable=x.is_cuda)
    norms = x.square().sum(-1)
    scale = (x-x.mean(0)).square().sum(1).mean()
    size = cfg.batch
    base = model.autoencoder

    def step():
        opt.zero_grad(set_to_none=True)
        i = torch.randint(len(x),(size,),device=x.device)
        t = .01+.98*torch.rand((size,1),device=x.device)
        xt = t*x[i]+(1.-t)*torch.randn_like(x[i])
        target = x[i] if cfg.sample_target else posterior(xt,t,x,norms)
        h = base.encode(xt,t)+adapter(xt,t)
        f,_ = experts(model.moe,h)
        g = model.moe.gate(h).softmax(1)
        y = base.decode(f.flatten(0,1)).unflatten(0,g.shape)
        if routing is not None:
            g = routing(h,t,y,g)
        soft = (y*g[...,None]).sum(1)
        hard_loss = ((y-target[:,None]).square().sum(-1)*g).sum(1)
        soft_loss = (soft-target).square().sum(-1)
        global_loss = (base.decode(h)-target).square().sum(-1)
        late = .5*(hard_loss+soft_loss)
        residual = torch.where(t[:,0]<ts,global_loss,late)
        loss = (residual/(1.-t[:,0]).square()).mean()/scale
        loss.backward()
        opt.step()
        return loss.detach()
    optimize(step,opt,[.002],cfg.steps,'noise')


def attach(net,state,device):
    adapter = NoiseEncoder(64).to(device)
    adapter.load_state_dict(state)
    net.autoencoder = Corrected(net,adapter)
    return net.eval()


def run(name,cfg,*,data_seed=1):
    dest = OUT/cfg.tag/f'{name}.pth'
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    net = load(name,cfg.source,cfg.device).requires_grad_(False)
    if getattr(net,'data_seed',1)!=data_seed:
        raise ValueError('Chart and data seeds differ')
    _,data,_,ts,_ = prepare(name,data_seed)
    x = data.to(cfg.device)
    if cfg.local_time:
        ts = local_time(net,x,ts)
    print('Switch',name,ts,flush=True)
    torch.manual_seed(cfg.seed)
    adapter = NoiseEncoder(x.shape[1]).to(cfg.device)
    fit(net,adapter,x,ts,cfg)
    t = x.new_full((len(x),1),.99)
    with torch.no_grad():
        h = net.autoencoder.encode(.99*x,t)
        attach(net,adapter.state_dict(),cfg.device)
        assert torch.equal(h,net.autoencoder.encode(.99*x,t))
    save_state(dest,dict(adapter=adapter.state_dict(),source=cfg.source,args=vars(cfg),ts=ts))
    print('DONE',name,flush=True)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('source')
    parser.add_argument('names',nargs='+',choices=SYSTEMS)
    parser.add_argument('--steps',type=int,default=5000)
    parser.add_argument('--seed',type=int,default=1)
    parser.add_argument('--batch',type=int,default=256)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--sample-target',action='store_true')
    parser.add_argument('--local-time',action='store_true')
    return parser.parse_args(argv)


if __name__=='__main__':
    cfg = arguments()
    for name in cfg.names:
        run(name,cfg)
