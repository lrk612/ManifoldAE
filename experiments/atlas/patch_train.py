"""Learn scalar charts on graph landmark responses without prescribing an expert phase."""
import torch

from pilot import smooth
from core.model import MoE_AE
from optimization import optimize
from learn import experts
from patch_basis import geometry,regress,chain_jets,local_jets,Response


def train(h,targets,steps):
    k,d = targets[3].shape[1:]
    moe = smooth(MoE_AE(64,d,k),6.).to(h.device)
    nn,scores,weight,coords,valid = targets
    neighbors = torch.as_tensor(nn,device=h.device)
    guide,w,z,valid = [torch.as_tensor(q,device=h.device,dtype=h.dtype)
                        for q in (scores,weight,coords,valid)]
    goal = guide.softmax(1)
    opt = torch.optim.Adam(moe.parameters(),lr=h.new_tensor(.003),fused=True,
                           capturable=h.is_cuda)
    coeff = h.new_tensor(.1)
    def step():
        opt.zero_grad(set_to_none=True)
        i = torch.randint(len(h),(128,),device=h.device)
        j = neighbors[i,torch.randint(neighbors.shape[1],i.shape,device=h.device)]
        ids = torch.cat((i,j))
        g = moe.gate(h[ids])
        y,code = experts(moe,h[ids])
        route = -(g.log_softmax(1)*goal[ids]).sum(1).mean()
        r = y-h[ids,None]
        geom = (r.square().mean(-1)*w[ids]).sum(1).mean()
        diff = (r[:128]-r[128:]).square().sum(-1)
        length = (h[i]-h[j]).square().sum(1).clamp_min(1.e-4)
        sec = (diff/length[:,None]*torch.minimum(w[i],w[j])).sum(1).mean()
        align = ((code-z[ids]).square().sum(-1)*w[ids]*valid[ids]).sum(1).mean()
        loss = geom+.1*route+.05*sec+coeff*align
        loss.backward()
        opt.step()
        return torch.stack((geom,route,sec,align)).detach()
    optimize(step,opt,[.003],steps,'geometry',anneal=lambda s:coeff.fill_(.1*(1-s)**2),floor=.01)
    return moe.eval()


def initialize(x,chain,seed,steps,mode='jet',stride=1,regular=False):
    torch.manual_seed(seed)
    h,targets = geometry(x,chain,seed)
    values = chain_jets(x,h) if chain else local_jets(x,h,48)
    step = .025
    if regular and not chain:
        c,v,b,off,_,_ = values
        t = ((x-c)*v).sum(1,keepdim=True)
        residual = x-c-t*v-.5*(t.square()-off)*b
        step = max(step,(4*float(residual.norm(dim=1).median()))**.5)
    enc = Response(tuple(v[::stride] for v in values),step,mode)
    with torch.no_grad():
        a = torch.cat([enc(b,b.new_zeros((len(b),1))) for b in x.split(128)]).float()
    moe = train(a,targets,steps)
    with torch.no_grad():
        scores = moe.gate(a)
        keep = scores.amax(1,keepdim=True)-scores<(6. if regular else 3.)
        f = []
        for expert in moe.experts:
            y,z = expert(a)
            f.append((z,y))
        dec = regress(f,x,keep,stride,regular)
    return enc,moe,dec



def fine_tune(enc,moe,dec,x,radius,steps,ts):
    """The discarded orthogonal error in v-loss is independent of the network."""
    if not steps:
        return
    # The radial operator uses double precision in both forward and backward.
    dec.values = torch.nn.Parameter(dec.values.double())
    rates = [1.e-6,3.e-5]
    params = [dict(params=list(moe.parameters())),dict(params=[dec.values])]
    for group,rate in zip(params,rates):
        group['lr'] = x.new_tensor(rate,dtype=torch.float32)
    opt = torch.optim.Adam(params,fused=True,capturable=x.is_cuda)
    b = 64
    with torch.no_grad():
        clean = torch.cat([enc(q,q.new_full((len(q),1),.01/(.99*radius))) for q in x.split(128)]).float()
        g = moe.gate(clean)
        w = (g.amax(1,keepdim=True)-g<.5).float()

    def step():
        opt.zero_grad(set_to_none=True)
        i = torch.randint(len(x),(b,),device=x.device)
        target = x[i]
        t = ts+(.99-ts)*torch.rand((b,1),device=x.device,dtype=x.dtype)
        sigma = (1-t)/(t*radius)
        hn = enc(target+torch.randn_like(target)*sigma,sigma).float()
        h = torch.cat([clean[i],hn])
        outputs = experts(moe,h)[0]
        prob = moe.gate(h).softmax(1)
        y = dec(outputs.flatten(0,1)).unflatten(0,prob.shape)
        diff = (y-target.float().repeat(2,1)[:,None]).square().sum(-1)
        # Clean candidates keep both ends of a switch. Soft always mixes decoded fields.
        both = (diff[:b]*w[i]).sum(1).mean()
        mix = ((y[:b]*prob[:b,:,None]).sum(1)-target.float()).square().sum(1).mean()
        v = ((diff[b:]*prob[b:]).sum(1)/(1.-t[:,0]).square()).mean()
        loss = both+mix+.01*v
        loss.backward()
        opt.step()
        return torch.stack((both,mix,v)).detach()
    optimize(step,opt,rates,steps,'v',floor=.01,every=500)
