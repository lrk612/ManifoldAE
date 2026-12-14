"""Repair orientation in a chart using only PCA frames of the training observations."""
import numpy as np
import torch
from scipy.sparse.csgraph import connected_components,minimum_spanning_tree
from scipy.sparse import csr_matrix
from torch import nn

from prior import graph


class Endpoint(nn.Module):
    """Fade out the local observation fit as noise approaches the clean endpoint."""
    def __init__(self,enc,radius):
        super().__init__()
        self.enc = enc
        self.radius = radius

    def forward(self,x,sigma):
        a = ((self.radius*sigma-.01/.99)/.04).clamp(0.,1.)
        w = a.square()*(3.-2.*a)
        return 8*x+w*(self.enc(x,sigma)-8*x)


def frames(x,d,neighbors=32):
    """The basis is unsigned. Use training neighbors without parameter or time labels."""
    _,ids = graph(x,neighbors)
    blocks = []
    for idx in np.array_split(ids,max(1,len(x)//128)):
        a = x[idx]
        blocks.append(np.linalg.svd(a-a.mean(1,keepdims=True),full_matrices=False)[2][:,:d])
    return np.concatenate(blocks)


def signs(x,basis,j):
    """Choose a consistent orientation per component by transporting frame signs."""
    adj = graph(x,min(12,len(x)-1))[0].tocoo()
    a,b = adj.row,adj.col
    dots = np.linalg.det(basis[a]@basis[b].transpose(0,2,1))
    ok = np.abs(dots)>.5
    graph0 = csr_matrix((adj.data[ok]/np.abs(dots[ok]),(a[ok],b[ok])),shape=adj.shape)
    tree = minimum_spanning_tree(graph0)
    tree = tree+tree.T
    count,label = connected_components(tree,directed=False)
    travel = np.ones(len(x))
    seen = np.zeros(len(x),bool)
    for root in np.unique(label,return_index=True)[1]:
        pending = [root]
        seen[root] = True
        while pending:
            u = pending.pop()
            for v in tree.indices[tree.indptr[u]:tree.indptr[u+1]]:
                if not seen[v]:
                    travel[v] = travel[u]*np.sign(np.linalg.det(basis[u]@basis[v].T))
                    seen[v] = True
                    pending.append(v)
    # If the remaining edges disagree, do not impose an arbitrary orientation.
    conflicts = np.count_nonzero((dots*travel[a]*travel[b]<0)&ok)//2
    det = np.linalg.det(j)
    for k in range(count):
        ids = label==k
        if np.sum(travel[ids]*np.sign(det[ids]))<0:
            travel[ids] *= -1
    return travel,conflicts,count


def adjust(design,tangent,w,sign,strength,steps=40,ridge=0.):
    """Project the derivative targets onto the chosen orientation with a scale floor."""
    q = tangent.reshape(-1,w.shape[0])
    gram = design.T@design
    # Squared Frobenius cost per clean training point keeps the correction small.
    gram += np.eye(len(w))*(1.e-5+len(design)*ridge**2)
    j0 = tangent@w
    vals = np.linalg.svd(j0,compute_uv=False)
    scale = np.median(vals[:,-1])*strength
    # A single linear solve per iteration, with the same normal matrix.
    penalty = .15**2
    lhs = gram+penalty*(q.T@q)
    gain = np.linalg.solve(lhs,penalty*q.T)
    current = w.copy()
    for _ in range(steps):
        u,s,vt = np.linalg.svd(tangent@current,full_matrices=False)
        flip = np.linalg.det(u@vt)*sign<0
        s[flip,-1] *= -1
        u[flip,:,-1] *= -1
        target = (u*np.maximum(s,scale)[:,None,:])@vt
        current = w+gain@(target-j0).reshape(len(q),-1)
    return current,scale


@torch.no_grad()
def repair(moe,x,strength):
    h = (8*x).float()
    logits = moe.gate(h)
    gap = logits.amax(1,keepdim=True)-logits
    d = moe.experts[0].encoder[-1].out_features
    obs = x.cpu().numpy()
    basis = frames(obs,d)
    rows = []
    for k,e in enumerate(moe.experts):
        ids = (gap[:,k]<1.5).cpu().numpy()
        if ids.sum()<=d:
            raise ValueError('Too few points in expert support.')
        linear,act,out = e.encoder
        b = basis[ids]
        a = linear(h[torch.as_tensor(ids,device=x.device)])
        # Derivative of the fixed Softplus basis, along the locally fitted tangent.
        features = act(a).double().cpu().numpy()
        da = torch.sigmoid(a*act.beta).double().cpu().numpy()
        tangent = 8*(b@linear.weight.double().cpu().numpy().T)*da[:,None]
        w = out.weight.T.double().cpu().numpy()
        j = tangent@w
        orient,bad,cc = signs(obs[ids],b,j)
        z = features-features.mean(0)
        update,scale = adjust(z,tangent,w,orient,0. if bad else strength)
        if bad:
            update = w
        out.bias.add_(torch.as_tensor(features.mean(0)@(w-update),device=x.device,dtype=out.bias.dtype))
        out.weight.copy_(torch.as_tensor(update.T))
        after = tangent@update
        def wrong(v):
            return int(np.sum(np.linalg.det(v)*orient<=0))
        def minimum(v):
            return float(np.linalg.svd(v,compute_uv=False)[:,-1].min())
        rows.append(dict(expert=k,n=len(j),components=cc,conflicts=bad,
                         before=wrong(j),after=wrong(after),min_before=minimum(j),
                         min_after=minimum(after),threshold=scale,
                         move=np.linalg.norm(z@(update-w),axis=1).max()))
    return rows
