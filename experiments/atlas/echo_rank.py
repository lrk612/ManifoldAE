"""Train the coordinate head against signed, local tangent collapse using observations only."""
import numpy as np
import torch
from scipy.spatial import cKDTree

from domain_frame import frames
from domain_ring import patches,probe_points
from verify import encode


def signed(j):
    """A signed scale comparable to the minimum singular value for d=1,2."""
    if j.size(-1)==1:
        return j[...,0,0]
    if j.shape[-2:]!=(2,2):
        raise ValueError('Only dimensions one and two were tested')
    a,b,c,d = j.flatten(-2).unbind(-1)
    return (a*d-b*c)/j.square().sum((-2,-1)).clamp_min(1.e-16).sqrt()


def votes(x,basis,score):
    # Transport signs only between aligned tangent planes within the same chart.
    # Reversing one frame reverses its target, without changing any loss.
    ids = cKDTree(x).query(x,k=min(13,len(x)))[1].reshape(len(x),-1)
    dots = np.linalg.det(basis[:,None]@basis[ids].swapaxes(-1,-2))
    valid = np.abs(dots)>.5
    vote = np.sign(dots*score[ids])*valid
    opinion = vote.sum(1)
    keep = (valid.sum(1)>=5)&(np.abs(opinion)>=.5*valid.sum(1))
    return torch.from_numpy(np.sign(opinion)*keep)


def train_head(design,tangents,head,sign,level,*,rms=False):
    """Penalize the weakest signed derivatives and retain original learned coordinates."""
    original = head.weight.detach().T
    def evaluate(w):
        return sign*signed(tangents@w)/level
    start = evaluate(original)
    # Whiten the coordinate readout to make an isotropic penalty approximate the
    # training-mean squared code displacement. No whitening layer at inference.
    center = design.mean(0)
    features = design-center
    cov = features.T@features/len(features)
    ridge = 1.e-5*cov.trace().clamp_min(1.e-10)
    chol = torch.linalg.cholesky(cov+ridge*torch.eye(len(cov),dtype=cov.dtype))
    radius = (features@original).square().sum(1).mean().sqrt().clamp_min(1.e-8)
    transform = torch.linalg.inv(chol.T)*radius
    delta = torch.zeros_like(original.contiguous(),requires_grad=True)
    count = calls = 0
    # Recheck all probes after each update. A smooth squared hinge with margin
    # 5% of the chart median stays inactive on initially well-conditioned charts.
    active = torch.zeros(len(start),dtype=torch.bool)
    for _ in range(5):
        value = evaluate(original+transform@delta.detach())
        if value.min()>=.045:
            break
        active[value.topk(min(64,len(value)),largest=False).indices] = True
        block,target = tangents[active],sign[active]
        opt = torch.optim.LBFGS([delta],lr=1.,max_iter=30,tolerance_grad=1.e-10,
                                tolerance_change=1.e-13,line_search_fn='strong_wolfe')
        def loss():
            nonlocal calls
            calls += 1
            opt.zero_grad(set_to_none=True)
            j = block@(original+transform@delta)
            shortfall = (.05-target*signed(j)/level).relu()
            loss = delta.square().sum()+shortfall.square().sum()
            loss.backward()
            return loss
        with torch.enable_grad():
            opt.step(loss)
        count += 1
    # Trust region in whitened coordinates, including for inconsistent votes.
    budget = delta.detach().norm()
    audit = {}
    if rms:
        # Keep the original ridge objective. Only the final trust-region test
        # uses the actual centered codes instead of a regularized upper bound.
        raw = transform@delta.detach()
        raw_score = evaluate(original+raw)
        drift0 = (features@raw).square().sum(1).mean().sqrt()/radius
        audit = dict(proxy_norm=float(budget),raw_drift=float(drift0),
                     raw_min=float(raw_score.min()),raw_remaining=int((raw_score<0).sum()))
        budget = drift0
    factor = float(.01/budget.clamp_min(.01))
    change = transform@(delta.detach()*factor)
    with torch.no_grad():
        if count:
            head.weight.add_(change.T)
            head.bias.sub_(center@change)
        end = evaluate(head.weight.T)
        if not torch.isfinite(end).all():
            raise ArithmeticError('Divergent neural coordinate training')
        drift = (features@change).square().sum(1).mean().sqrt()/radius
    return dict(rounds=count,calls=calls,factor=factor,weak=int((start<.045).sum()),active=int(active.sum()),
                before=float(start.min()),after=float(end.min()),negative=int((start<0).sum()),
                remaining=int((end<0).sum()),drift=float(drift),**audit)


def probes(x,d):
    # The tangent estimate at each ring point is expressed in its anchor frame.
    basis = frames(x,d)
    rad,coef = patches(x,basis)
    p,b = probe_points(x,basis,rad,coef)
    center = basis+coef[:,:d]
    u,_,v = np.linalg.svd(center,full_matrices=False)
    return (np.concatenate([x[:,None],p],1),
            np.concatenate([(u@v)[:,None],b],1))


def representation(net,points,dirs):
    """One frozen encoder JVP per direction, shared by all experts."""
    f = points.reshape(-1,points.shape[-1])
    v = dirs.reshape(len(f),-1,f.size(1))
    rows = []
    for x,b in zip(f.split(2048),v.split(2048)):
        p = x.repeat_interleave(b.size(1),dim=0)
        y,dy = torch.func.jvp(lambda t: encode(net,t),(p,),(b.flatten(0,1),))
        h = y[::b.size(1)]
        s = net.moe.gate(h)
        rows.append((h,dy.view(len(x),b.size(1),-1),s.amax(1,keepdim=True)-s))
    return [torch.cat(r).unflatten(0,points.shape[:2]) for r in zip(*rows)]


@torch.no_grad()
def train(net,x,control=False,refine=None,*,rms=False):
    d = net.moe.experts[0].encoder[-1].out_features
    p,b = probes(x.numpy(),d)
    h,dh,gap = representation(net,torch.from_numpy(p),torch.from_numpy(b))
    records = []
    for k,expert in enumerate(net.moe.experts):
        linear,act,head = expert.encoder
        ids = torch.where((gap[:,:,k]<.5).any(1))[0]
        record = dict(expert=k,anchors=len(ids),owners=int((gap[:,0,k]==0).sum()),
                      eligible=0,probes=0,rounds=0,calls=0)
        if len(ids)<5:
            records.append(record)
            continue
        pre = linear(h[ids])
        tangent = (dh[ids]@linear.weight.T)*torch.sigmoid(act.beta*pre)[:,:,None,:]
        a = signed(tangent[:,0]@head.weight.T)
        orient = votes(x[ids].numpy(),b[ids.numpy(),0],a.numpy())
        valid = (gap[ids,:,k]<.5)&(orient[:,None]!=0)
        if control:
            valid[:,1:] = False
        owners = gap[ids,0,k]<.5
        record.update(eligible=int((orient!=0).sum()),probes=int(valid.sum()))
        records.append(record)
        if not valid.any() or not owners.any():
            continue
        level = a[owners].abs().median().clamp_min(1.e-8)
        targets = orient[:,None].expand_as(valid)[valid]
        t = tangent[valid]
        if refine is not None:
            value = orient[:,None]*signed(tangent@head.weight.T)/level
            weak = value.masked_fill(~valid,torch.inf).amin(1)
            take = weak.argsort()[:64]
            take = take[weak[take]<.25]
            if len(take):
                extra,labels = refine(net,k,ids[take],orient[take])
                record.update(focused=len(take),added=len(extra))
                t,targets = torch.cat([t,extra]),torch.cat([targets,labels])
        stats = train_head(act(pre[owners,0]),t,head,targets,level,rms=rms)
        record.update(level=float(level),**stats)
    return records
