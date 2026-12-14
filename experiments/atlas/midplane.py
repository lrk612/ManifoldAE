"""Fit one smooth output displacement per chart to values and shared tangent planes."""
import copy

import torch

import bounded_shift as shift
from chart_step import decode_frame
from matched_projection import wrap
from spatial_fit import margins
from verify import encode


def halfway(Q,P):
    """Corresponding unit tangent directions. Orthogonal pairs carry zero weight."""
    U,c,V = torch.linalg.svd(Q.mT@P,full_matrices=False)
    a,b = Q@U,P@V.mT
    c = c.clamp(0.,1.)
    return a,b,(a+b)/(2.+2.*c[:,None]).sqrt(),c


def design_rows(basis,values,idx,axes):
    """Derivative of each basis function in the specified ambient directions."""
    origin,width,centers,A = basis[:4]
    delta = (values[idx]-origin)/width
    return (A[idx,:,None]*((centers[None]-delta[:,None])@axes)/width).mT


def solve(basis,x,y,links,degree):
    _,width,_,A,_,chol = basis
    rhs = A.T@(x-y)
    base = torch.cholesky_solve(rhs,chol)
    plain,info = shift.bounded(basis,base)
    if not links:
        return plain,copy.deepcopy(plain),dict(pairs=0,angle=0.,**info)
    idx,q,target,c = [torch.cat(t) for t in zip(*links)]
    d = q.shape[-1]
    # One unit of weight per shared site, split across its neighbours and axes.
    scale = (width*c/(d*degree[idx,None]).sqrt())[:,:,None]
    X = (design_rows(basis,y,idx,q)*scale).flatten(0,1)
    Y = ((target-q).mT*scale).flatten(0,1)
    gram = chol@chol.T+X.T@X
    W = torch.cholesky_solve(rhs+X.T@Y,torch.linalg.cholesky(gram))
    layer,stats = shift.bounded(basis,W)
    return plain,layer,dict(pairs=len(idx),angle=float((1.-c.square()).mean()),**stats)


@torch.no_grad()
def compare(ref,points):
    net = copy.deepcopy(ref).double().eval()
    points = points.double()
    h = torch.cat([encode(net,p) for p in points.split(512)])
    use = margins(net,h)>0
    degree = (use.sum(1)-1).to(points)
    loc = use.long().cumsum(0)-1
    features,frames,shared = [],[],[]
    for k,e in enumerate(net.moe.experts):
        ids = use[:,k]
        if not ids.any():
            raise ValueError('Missing chart support.')
        batches = []
        for v in h[ids].split(512):
            z = e.encoder(v)
            batches.append(decode_frame(e.encoder.branch,e.encoder.shared,z))
        y,B = [torch.cat(t) for t in zip(*batches)]
        Q,s,_ = torch.linalg.svd(B,full_matrices=False)
        if (s[:,-1]<=1.e-12).any():
            raise ArithmeticError('Cannot align a degenerate decoding frame.')
        features.append(y)
        frames.append(Q)
        shared.append([])

    for i in range(len(frames)):
        for j in range(i):
            ids = use[:,i]&use[:,j]
            if not ids.any():
                continue
            a,b = loc[ids,i],loc[ids,j]
            u,v,m,c = halfway(frames[i][a],frames[j][b])
            shared[i].append((a,u,m,c))
            shared[j].append((b,v,m,c))

    controls,layers,rows = [],[],[]
    for k,y in enumerate(features):
        ids = use[:,k]
        basis = shift.design(y)
        if basis is None:
            raise ValueError('Need two distinct decoded centers per chart.')
        plain,layer,stats = solve(basis,points[ids],y,shared[k],degree[ids])
        rows.append(dict(expert=k,n=len(y),**stats))
        controls.append(plain)
        layers.append(layer)
    field = shift.install(ref,{'field':controls})['field']
    frame = shift.install(ref,{'field':layers})['field']
    return dict(base=ref,field=field,frame=frame,matched=wrap(field),paired=wrap(frame)),rows
