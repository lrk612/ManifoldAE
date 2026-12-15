"""Chart-wise secant constraints using only unordered training observations."""
import argparse
import torch

from cross_derivative import local
from join_train import fit, location, network
from origin_fit import digest
from pilot import OUT, prepare, save_state
from report import table

PAIRS = ('random','nearest','frozen','signed','bound')
DOMAIN = ('plain','hinge','rim')
ARMS = (*PAIRS,'edges',*DOMAIN)


def matrices(x,y):
    """Squared observation and residual distances and their inner product."""
    x = x.double()
    r = y.double()-x
    def delta(v):
        return v.diagonal()[:,None]+v.diagonal()[None,:]-v-v.T
    return delta(x@x.T).clamp_min(0),delta(r@r.T).clamp_min(0),delta(r@x.T)


def penalties(x,y,scale,mode):
    # The tiny-distance floor is a weight, not a change in the target inequality.
    dx,dy = x[:,1]-x[:,0],y[:,1]-y[:,0]
    q = dx.square().sum(1)
    den = q.clamp_min(1.e-5*scale)
    if mode=='bound':
        violation = (dy-dx).norm(dim=1)-.5*dx.norm(dim=1)
        return violation.relu().square()/den
    return ((.5*q-(dy*dx).sum(1)).relu()/den).square()


def hardest(q,r,c,scale,mode):
    den = q.clamp_min(1.e-5*scale)
    # Rank nonpositive margins too, so newly violated pairs can enter the loss.
    if mode=='bound':
        score = (r.sqrt()-.5*q.sqrt())/den.sqrt()
    else:
        score = (-.5*q-c)/den
    if mode=='nearest':
        score = -q
    return score.masked_fill(q<=1.e-14*scale,-torch.inf).argmax(1)


class PairGuard:
    def __init__(self,net,x,h,idx,k,scale,seed,mode):
        self.net,self.x,self.h = net,x,h
        self.idx,self.k,self.scale = idx,k,scale
        self.mode = mode
        self.partner = idx.clone()
        self.parts = [(j,(k==j).nonzero().flatten()) for j in range(len(net.moe.experts))]
        self.rng = torch.Generator(device=x.device).manual_seed(seed+7419)
        self.history = []
        self.refresh(0.)

    @torch.no_grad()
    def refresh(self,progress):
        if progress and self.mode in ('nearest','frozen'):
            return
        for j,rows in self.parts:
            n = len(rows)
            if n<2:
                continue
            ids = self.idx[rows]
            if self.mode=='random':
                offset = torch.randint(1,n,(n,),device=ids.device,generator=self.rng)
                select = (torch.arange(n,device=ids.device)+offset)%n
            else:
                z,_ = self.net.moe.experts[j](self.h[ids])
                y = self.net.autoencoder.decode(z)
                select = hardest(*matrices(self.x[ids],y),self.scale,self.mode)
            self.partner[rows] = ids[select]
        self.history.append(dict(progress=progress,selected=digest(self.partner)))

    def loss(self,net,h,a):
        ids = torch.stack((self.idx[a],self.partner[a]),1)
        enc = [e.encoder for e in net.moe.experts]
        dec = [e.decoder for e in net.moe.experts]
        z = local(enc,self.k[a],h[ids])
        y = net.autoencoder.decode(local(dec,self.k[a],z))
        return .0025*penalties(self.x[ids],y,self.scale,self.mode).mean()


def build(arm,history):
    def factory(*args):
        if arm in PAIRS:
            obj = PairGuard(*args,arm)
        elif arm=='edges':
            from sector_edges import EdgeGuard
            obj = EdgeGuard(*args)
            loss = obj.loss
            obj.loss = lambda net,h,a:.0025*loss(net,h,a)
        elif arm in DOMAIN:
            from sector_domain import DomainGuard
            obj = DomainGuard(*args,arm)
        else:
            raise ValueError(arm)
        history.append(obj)
        return obj
    return factory


def run(tag,name,seed,arm,device,clean=False):
    if clean:
        if name!='lorenz':
            raise ValueError(name)
        from pilot import load
        net = load(name,f'joinClean/start/s{seed}',device)
    else:
        net = network(tag,name,seed,'start',device)
    dst = location(tag,name,seed,arm)
    prefix = OUT/tag/f'{name}_{seed}_{arm}'
    if dst.exists() or prefix.with_name(prefix.name+'_train.csv').exists():
        raise FileExistsError(dst)
    x = prepare(name,net.data_seed)[1].to(device).contiguous()
    history = []
    base = 'joint' if arm in DOMAIN else 'difference'
    info = fit(net,x,seed,base,extra=build(arm,history))
    orig, = history
    if arm in DOMAIN:
        info.update(observed=orig.observed,rim=orig.rim,fallback=orig.fallback,bank_id=digest(orig.bank))
    elif getattr(orig,'history',None):
        table(prefix.with_name(prefix.name+'_mine.csv'),orig.history)
    row = dict(name=name,seed=seed,arm=arm,data_seed=net.data_seed,base=base,clean=int(clean),**info)
    dst.parent.mkdir(parents=True,exist_ok=True)
    save_state(dst,dict(model=net.state_dict(),**row))
    if not clean:
        network(tag,name,seed,arm)
    table(prefix.with_name(prefix.name+'_train.csv'),[row])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('name')
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--arm',choices=ARMS,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--clean',action='store_true')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
