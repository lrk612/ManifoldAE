"""Distance-matched directions for each collision, using independent observed tracks."""
import torch
from torch.nn.functional import normalize


def control(x,target,frames,exclude,runs,block=128):
    """Closest length within 10%, excluding both trajectories involved in the root."""
    if (x.shape!=target.shape or x.ndim!=2 or exclude.shape!=(len(x),2)
            or frames.ndim!=2 or runs.shape!=(len(frames),) or block<1):
        raise ValueError('Invalid reference chords.')
    selected,ok = [],[]
    if not len(frames):
        return runs.new_zeros(len(x)),runs.new_zeros(len(x)).bool()
    length = (x-target).norm(dim=1)
    if (length<=0).any():
        raise ValueError('Zero reference chord.')
    for i in range(0,len(x),block):
        r = slice(i,i+block)
        dist = torch.cdist(x[r],frames,compute_mode='donot_use_mm_for_euclid_dist')
        keep = (runs!=exclude[r,:1])&(runs!=exclude[r,1:])
        delta = (dist-length[r,None]).abs().masked_fill(~keep,torch.inf)
        best,j = delta.min(1)
        selected.append(j)
        ok.append(best<=.1*length[r])
    return torch.cat(selected),torch.cat(ok)


def contrast(net,k,q,indices,frames,track,support):
    """Same anchor, same expert and similar separation, using both ends as anchors."""
    other = q.view(-1,2,q.size(1)).flip(1).flatten(0,1)
    pts = frames[support[:,k]]
    ids = track[indices].repeat_interleave(2,0)
    j,valid = control(q,other,pts,ids,track[support[:,k]])
    if not valid.any():
        return q.new_empty((0,7))
    x,y,u = q[valid],other[valid],pts[j[valid]]
    branch = net.moe.experts[k]
    z = branch.encoder(net.autoencoder.encode(.99*x,x.new_full((len(x),1),.99)))
    def decode(p):
        return net.autoencoder.decode(branch.decoder(p))
    eye = torch.eye(z.size(1),device=z.device,dtype=z.dtype)
    jac = torch.stack([torch.func.jvp(decode,(z,),(v.expand_as(z),))[1] for v in eye],2)
    basis,s,_ = torch.linalg.svd(jac,full_matrices=False)
    if (s[:,-1]<=1.e-8*s[:,0]).any():
        raise ArithmeticError('Degenerate tangent plane.')
    diff = torch.stack([y-x,u-x],1)
    lengths = diff.norm(dim=2)
    unit = normalize(diff,dim=2)
    projected = unit@basis
    def reconstruct(p):
        h = net.autoencoder.encode(.99*p,p.new_full((len(p),1),.99))
        return decode(branch.encoder(h))
    jvp = torch.stack([torch.func.jvp(reconstruct,(x,),(w,))[1] for w in unit.unbind(1)],1)
    defect = (jvp-projected@basis.transpose(1,2)).norm(dim=2)
    rel = (lengths[:,1:]/lengths[:,:1]-1.).abs()
    return torch.cat([projected.norm(dim=2),rel,jvp.norm(dim=2),defect],1)


def summarize(pairs):
    r = torch.cat(pairs)
    if not len(r):
        raise ValueError('No matched controls.')
    a,b,err,ja,jb,da,db = r.unbind(1)
    if not torch.isfinite(r).all() or (a>ja+da+1.e-8).any() or (b>jb+db+1.e-8).any():
        raise ArithmeticError('Invalid directional bound.')
    return dict(matched=len(r),original=float(a.median()),control=float(b.median()),
                smaller=int((a<b).sum()),case_low=int((a<.25).sum()),
                control_low=int((b<.25).sum()),relative_max=float(err.max()),
                push=float(ja.median()),other_push=float(jb.median()),
                defect=float(da.median()),other_defect=float(db.median()),
                low_both=int(((ja<.25)&(da<.25)).sum()))
