"""Smooth residual corrections on the code or the decoded observation of ONE expert."""
import copy

import torch
from torch import nn

from chart_regression import Shared,centers
from spatial_fit import margins
from verify import encode


TAGS = ('code','field','margin')
LIMIT = .5


def kernel(v,c):
    # Direct differences avoid cancellation for nearby outliers. Chunk long
    # fields and keep forward-mode differentiation available in every block.
    if v.ndim!=2 or c.ndim!=2 or v.size(1)!=c.size(1):
        raise ValueError('Expected two matrices of the same width.')
    limit = max(1,2**22//max(1,c.numel()))
    def block(x):
        return (-.5*(x[:,None]-c).square().sum(2)).exp()
    if len(v)<=limit:
        return block(v)
    return torch.cat([block(x) for x in v.split(limit)])


class Shift(nn.Module):
    """Store normalized centers and physical coefficients. Output a displacement."""
    def __init__(self,origin,width,c,coeff):
        super().__init__()
        self.register_buffer('origin',origin)
        self.register_buffer('width',width)
        self.register_buffer('c',c)
        self.register_buffer('coeff',coeff)

    def forward(self,x):
        if not len(self.c):
            return torch.zeros_like(x)
        return kernel((x-self.origin)/self.width,self.c)@self.coeff


class Code(nn.Module):
    def __init__(self,decoder,shift):
        super().__init__()
        self.decoder,self.shift = decoder,shift

    def forward(self,z):
        return self.decoder(z+self.shift(z))


class Field(nn.Module):
    """Use y decoded from z, never the encoder input, to predict the residual."""
    def __init__(self,decoder,shared,shift):
        super().__init__()
        self.decoder,self.shared,self.shift = decoder,shared,shift

    def forward(self,z):
        f = self.decoder(z)
        return torch.cat((f,self.shift(self.shared.decode(f))),1)


def design(v):
    """Farthest-first centers with a single training-derived length per chart."""
    origin = v.mean(0)
    x = v-origin
    c = centers(x,min(64,max(4,len(x)//4)))
    if len(c)<2:
        return None
    d = torch.cdist(c,c,compute_mode='donot_use_mm_for_euclid_dist')
    width = d.kthvalue(min(3,len(c)),dim=1).values.median().clamp_min(1.e-8)
    c = c/width
    A = kernel(x/width,c)
    gram = kernel(c,c)
    gram.diagonal().add_(1.e-8)
    H = A.T@A
    H.add_(gram,alpha=.01*float(H.diagonal().mean().clamp_min(1.e-8)))
    return origin,width,c,A,gram,torch.linalg.cholesky(H)


def normal_fit(A,r,chol,coef,index,unit):
    """Add losses along overlap normals to the existing vector regression."""
    if not len(index):
        return coef
    B = A[index]
    V = torch.cholesky_solve(B.T,chol)
    K = (B@V)*(unit@unit.T)
    # Equalize the precision of one extra observation and its mean leverage.
    K.diagonal().add_(K.diagonal().mean().clamp_min(1.e-8))
    rhs = ((r[index]-B@coef)*unit).sum(1)
    return coef+V@(torch.linalg.solve(K,rhs)[:,None]*unit)


def bounded(basis,W,limit=LIMIT):
    """The spectral norm of L^T W / width bounds the displacement Jacobian."""
    if not 0.<limit<1.:
        raise ValueError('The derivative bound must be strictly below one.')
    origin,width,c,_,gram,_ = basis
    def bound(coeff):
        a = torch.linalg.cholesky(gram).T@coeff
        return float(torch.linalg.eigvalsh(a@a.T)[-1].clamp_min(0.).sqrt()/width)
    before = bound(W)
    shrink = min(1.,limit/max(1.e-12,before))
    W = W*shrink
    after = bound(W)
    if not after<=limit+1.e-8:
        raise ArithmeticError('Invalid Lipschitz bound.')
    return Shift(origin,width,c,W),dict(centers=len(c),width=float(width),before=before,
                                        shrink=shrink,after=after)


def blank(x):
    empty = x[:0]
    return (Shift(x.new_zeros(x.size(1)),x.new_ones(()),empty,empty),
            dict(centers=0,width=1.,before=0.,shrink=1.,after=0.))


def fit(v,r,normals=None):
    basis = design(v) if len(v)>1 else None
    if basis is None:
        return [blank(v) for _ in range(1 if normals is None else 2)]
    A,chol = basis[3],basis[5]
    W = torch.cholesky_solve(A.T@r,chol)
    out = [bounded(basis,W)]
    if normals is not None:
        out.append(bounded(basis,normal_fit(A,r,chol,W,*normals)))
    return out


def normals(net,y,m):
    """Only originally shared training points with insufficient margin supply a normal."""
    shared = (m>0).sum(1)>1
    ids,targets = [],[]
    for part in torch.where(shared)[0].split(128):
        if not len(part):
            continue
        margin = margins(net,encode(net,y[part]))
        i,j = torch.where((m[part]>0)&(margin<.5*m[part]))
        if not len(i):
            continue
        with torch.enable_grad():
            v = y[part[i]].detach().requires_grad_(True)
            loss = margins(net,encode(net,v)).gather(1,j[:,None]).sum()
            grad, = torch.autograd.grad(loss,v)
        g = grad.norm(dim=1)
        keep = g>1.e-12
        ids.append(part[i[keep]])
        targets.append(grad[keep]/g[keep,None])
    if not ids:
        return torch.where(shared)[0][:0],y[:0]
    return torch.cat(ids),torch.cat(targets)


@torch.no_grad()
def learn(ref,points):
    """All fits are performed in float64 on the same training observations."""
    net = copy.deepcopy(ref).double().eval().requires_grad_(False)
    points = points.double()
    batch = 64 if points.size(1)>1024 else 512
    h = torch.cat([encode(net,u) for u in points.split(batch)])
    m = margins(net,h)
    maps,records = {tag:[] for tag in TAGS},[]
    for k,e in enumerate(net.moe.experts):
        use = m[:,k]>0
        x = points[use]
        if len(x):
            f,z = [torch.cat(b) for b in zip(*(e(v) for v in h[use].split(batch)))]
            y = torch.cat([net.autoencoder.decode(u) for u in f.split(batch)])
            g = torch.cat([e.encoder(encode(net,u)) for u in y.split(batch)])
            constraints = normals(net,y,m[use])
            results = fit(g,z-g)+fit(y,x-y,constraints)
            n = len(constraints[0])
        else:
            d = e.decoder[0].in_features
            results = [blank(x.new_empty((0,d))),blank(x),blank(x)]
            n = 0
        for tag,(layer,info) in zip(TAGS,results):
            records.append(dict(tag=tag,expert=k,n=len(x),normals=n if tag=='margin' else 0,**info))
            maps[tag].append(layer)
    return maps,records


def install(ref,maps):
    out = {'base':ref}
    for tag,layers in maps.items():
        model = copy.deepcopy(ref)
        p = next(model.parameters())
        if tag not in TAGS or len(layers)!=model.moe.n_experts:
            raise ValueError('Inconsistent shift set.')
        for e,layer in zip(model.moe.experts,layers):
            layer = copy.deepcopy(layer).to(p)
            e.decoder = (Code(e.decoder,layer) if tag=='code' else
                         Field(e.decoder,model.autoencoder,layer))
        if tag!='code':
            model.autoencoder = Shared(model.autoencoder,layers[0].origin.numel())
        out[tag] = model.eval().requires_grad_(False)
    return out


def compare(ref,x):
    maps,logs = learn(ref,x)
    return install(ref,maps),logs
