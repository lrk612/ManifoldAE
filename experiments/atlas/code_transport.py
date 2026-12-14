"""Fit a smooth observation-to-code correction in the decoder's tangent metric."""
import copy

import numpy as np
import torch
from torch import nn
from scipy.optimize import minimize

import bounded_shift as shift
from chart_step import decode_frame
from junction import scores
from landing_fit import pairs
from landing_shield import near_passing
from spatial_fit import margins
from verify import encode


TAGS = ('fit','carry','guard','retain')


class Move(nn.Module):
    """The new encoder still emits d coordinates. The inverse is untouched."""
    def __init__(self,source,layer):
        super().__init__()
        self.source,self.layer = source,layer

    def forward(self,h):
        c = self.source
        x,t = h[:,-c.D-1:-1],h[:,-1:]
        ratio = ((1.-t)/t).square()
        alpha = (c.variance+(.01/.99)**2)/(c.variance+ratio).clamp_min(1.e-12)
        return c(h)+alpha.clamp_max(1.)*self.layer(x)


def install(base,layers):
    net = copy.deepcopy(base)
    if len(layers)!=len(net.moe.experts):
        raise ValueError('Missing chart.')
    for e,layer in zip(net.moe.experts,layers):
        e.encoder = Move(e.encoder,copy.deepcopy(layer))
    return net


def metric(A,gram,n,B,r,J,delta,p,scale):
    """Ridge regression for W with physical (not chart-unit) penalties."""
    tangent = B.transpose(1,2)
    G = tangent@B
    rhs = (tangent@r[:,:,None]).squeeze(2)
    average = G.mean(0)
    if scale:
        C = J-(p[:,:,None]*J).sum(1,keepdim=True)
        adjoint = C.transpose(1,2)*(scale**2*p[:,None])
        G = G+adjoint@C
        diff = delta-(p*delta).sum(1,keepdim=True)
        rhs = rhs+(adjoint@diff[:,:,None]).squeeze(2)
    d = B.size(2)
    # Order coefficients by coordinate first. Avoid a [N,D,centers,d] design.
    H = torch.cat([torch.cat([A.T@(G[:,a,b,None]*A) for b in range(d)],1)
                   for a in range(d)],0)
    ridge = .01*A[:n].square().sum()/A.size(1)
    H += ridge*torch.kron(average.contiguous(),gram.contiguous())
    L = torch.linalg.cholesky(.5*(H+H.T))
    w = torch.cholesky_solve((rhs.T@A).reshape(-1,1),L)
    return w.view(d,-1),L


def adjust(w,L,C,gap):
    """Minimum motion in the reconstruction metric, with soft inequality constraints."""
    if not len(C):
        return w
    R = torch.linalg.solve_triangular(L,C.T,upper=False).T
    norm = R.norm(dim=1)
    good = norm>1.e-12
    if not good.any():
        return w
    R = R[good]/norm[good,None]
    q = (gap[good]/norm[good]).cpu().numpy()
    gram = (R@R.T).cpu().numpy()
    gram.flat[::len(gram)+1] += .01
    def objective(a):
        y = gram@a
        return (.5*y-q)@a,y-q
    solution = minimize(objective,np.zeros_like(q),jac=True,method='L-BFGS-B',
                        bounds=[(0.,None)]*len(q),options=dict(maxiter=100,ftol=1.e-12))
    dual = torch.as_tensor(solution.x,device=C.device)
    update = torch.linalg.solve_triangular(L.T,(R.T@dual)[:,None],upper=True)
    if not torch.isfinite(update).all():
        raise ArithmeticError('Nonfinite correction.')
    return w+update.view_as(w)


def row(A,B,i,normal):
    """Response of a single decoded scalar to the flattened coordinate map."""
    u = torch.einsum('bDd,bD->bd',B[i],normal)
    return (u[:,:,None]*A[i,None,:]).flatten(1)


def select(gap,limit):
    idx = torch.where(gap>0)[0]
    return idx if len(idx)<=limit else idx[gap[idx].topk(limit).indices]


class Fit:
    def __init__(self,net,e,x,h,n,unit,dtype):
        self.net,self.e,self.x,self.unit,self.dtype = net,e,x,unit,dtype
        self.n = n
        self.z = e.encoder(h)
        basis = shift.design(x[:n])
        if basis is None:
            raise ValueError('Insufficient distinct training points.')
        self.origin,self.width,self.c,A,self.gram,_ = basis
        self.A = torch.cat((A,shift.kernel((x[n:]-self.origin)/self.width,self.c)))
        self.y,self.B = decode_frame(e.decoder,e.encoder.shared,self.z)
        self.s = net.moe.gate(h)
        self.gate,self.J = scores(net.autoencoder.base,net.moe.gate.gate,self.y,self.B)
        self.p = (self.s/.5).softmax(1)
        self.r = self.y-x
        self.mse = self.r.square().sum()
        self.error = self.r.norm(dim=1)
        self.idx = torch.where(self.error<=unit)[0]
        m = margins(net,h)
        self.shared = torch.where((m>0).sum(1)>1)[0]
        self.initial = margins(net,encode(net,self.y[self.shared]))
        self.keep = (m[self.shared]>0)&(self.initial>0)
        edge,dx,dr = near_passing(x,self.r)
        self.i,self.j = edge.T
        self.dx,self.dr = dx,dr

    def regression(self,weight):
        return metric(self.A,self.gram,self.n,self.B,-self.r,self.J,
                      self.s-self.gate,self.p,weight*self.unit)

    def repair(self,w,L):
        # Keep a quarter of original slack on previously passing tests.
        x,A,e = self.x,self.A,self.e
        i,j = self.i,self.j
        length = self.error[self.idx]
        for _ in range(16):
            y,B = decode_frame(e.decoder,e.encoder.shared,self.z+A@w.T)
            r = y-x
            point = r[self.idx].norm(dim=1)-(.75*self.unit+.25*length)
            pair = (r[i]-r[j]).norm(dim=1)-(.75*self.dx+.25*self.dr)
            a = select(point,96)
            b = select(pair/self.dx,256)
            u = self.idx[a]
            normal = nn.functional.normalize(r[j[b]]-r[i[b]],dim=1)
            C = [row(A,B,u,-nn.functional.normalize(r[u],dim=1)),
                 row(A,B,i[b],normal)-row(A,B,j[b],normal)]
            gap = [point[a],pair[b]]
            if len(self.shared):
                m = margins(self.net,encode(self.net,y[self.shared]))
                loss = (.25*self.initial-m).masked_fill(~self.keep,0.)
                ids = select(loss.flatten(),128)
                f = self.shared[ids//loss.size(1)]
                if len(ids):
                    with torch.enable_grad():
                        q = y[f].detach().requires_grad_(True)
                        v = margins(self.net,encode(self.net,q))
                        g, = torch.autograd.grad(v.gather(1,(ids%loss.size(1))[:,None]).sum(),q)
                    C.append(row(A,B,f,g))
                    gap.append(loss.flatten()[ids])
            if not any(len(a) for a in gap):
                break
            w = adjust(w,L,torch.cat(C),torch.cat(gap))
        return w

    def layer(self,w):
        return shift.Shift(self.origin,self.width,self.c,w.T.contiguous()).to(self.dtype).double()

    def retain(self,w):
        # Screen cheaply first. Acceptance requires *every* previously valid pair.
        for j in range(13):
            step = 2.**(-j)
            layer = self.layer(step*w)
            y = self.net.autoencoder.decode(self.e.decoder(self.z+layer(self.x)))
            r = y-self.x
            if r.square().sum()>self.mse or (r[self.idx].norm(dim=1)>self.unit).any():
                continue
            if (self.keep&(margins(self.net,encode(self.net,y[self.shared]))<=0)).any():
                continue
            if ((r[self.i]-r[self.j]).norm(dim=1)>=self.dx).any():
                continue
            if not len(pairs(self.x,self.r,r-self.r)):
                return layer,step
        return self.layer(torch.zeros_like(w)),0.

    def fit(self):
        point,_ = self.regression(0.)
        carried,L = self.regression(1.)
        guarded = self.repair(carried,L)
        accepted,step = self.retain(guarded)
        layers = dict(fit=self.layer(point),carry=self.layer(carried),
                      guard=self.layer(guarded),retain=accepted)
        records = {}
        for key,layer in layers.items():
            dz = layer(self.x)
            y = self.net.autoencoder.decode(self.e.decoder(self.z+dz))
            r = y-self.x
            lost = self.keep&(margins(self.net,encode(self.net,y[self.shared]))<=0)
            records[key] = dict(step=step if key=='retain' else 1.,near=len(self.i),
                mse=float(r.square().sum()/self.mse),lost=int(lost.sum()),
                errors=int((r.norm(dim=1)>self.unit).sum()),
                new_errors=int((r[self.idx].norm(dim=1)>self.unit).sum()))
        return layers,records


@torch.no_grad()
def train(ref,train,paths):
    from scale_policy import tie_points
    from spatial_audit import training
    dtype = train.dtype
    net = copy.deepcopy(ref).double().eval().requires_grad_(False)
    radius = (train.double()-train.double().mean(0)).norm()/len(train)**.5
    pts = torch.unique(torch.cat([p.flatten(0,1) for p in paths]).double(),dim=0)
    edge = list(tie_points(net,paths))
    h = torch.cat([encode(net,t) for t in pts.split(512)])
    mask = margins(net,h)>0
    maps,records = {k:[] for k in TAGS},[]
    for k,e in enumerate(net.moe.experts):
        idx = mask[:,k]
        q = torch.cat([p[(pair==k).any(1)] for p,pair in edge]) if edge else pts[:0]
        x = torch.cat((pts[idx],q))
        feat = torch.cat((h[idx],encode(net,q))) if len(q) else h[idx]
        fit = Fit(net,e,x,feat,len(x)-len(q),.05*radius,dtype)
        layers,log = fit.fit()
        for tag in TAGS:
            maps[tag].append(layers[tag])
            records.append(dict(tag=tag,expert=k,n=len(x),ties=len(q),**log[tag]))
        print(k,len(x),log['retain'],flush=True)
    variants = dict(base=net,**{k:install(net,v) for k,v in maps.items()})
    audit = list(training(variants,paths,train.double()))
    for row in audit:
        if row['tag']=='retain' and (row['added_bad'] or row['added_errors']):
            raise ValueError('New violation after replay.')
    return maps,records,audit
