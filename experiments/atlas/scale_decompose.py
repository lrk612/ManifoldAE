"""Attribute changes in directed C1 errors at matched temporal switch endpoints."""
import copy

import torch

from step_overlap import differential
from verify import encode


def _map(net,j,y):
    branch = net.moe.experts[j]
    return net.autoencoder.decode(branch.decoder(branch.encoder(encode(net,y))))


def _frame(net,i,j,x):
    """T = D psi_i, R = (D(psi_j o phi_j)(y) - I) T."""
    branch = net.moe.experts[i]
    z = branch.encoder(encode(net,x))
    def path(u):
        y = net.autoencoder.decode(branch.decoder(u))
        return torch.cat((y,_map(net,j,y)),1)
    values,deriv = differential(path,z)
    T,across = deriv.chunk(2,1)
    return z,values.chunk(2,1)[0],T,across-T


def _detail(old,new,i,j,x):
    _,y0,T0,R0 = _frame(old,i,j,x)
    _,y1,T1,R1 = _frame(new,i,j,x)
    def action(y,T):
        def residual(u):
            return _map(old,j,u)-u
        return torch.stack([torch.func.jvp(residual,(y,),(v,))[1] for v in T.unbind(2)],2)
    moved = action(y1,T1)
    parts = dict(source=action(y0,T1-T0),shift=moved-action(y0,T1),target=R1-moved)
    delta = R1-R0
    a,b = T0.norm(),T1.norm()
    u,v = R0.norm(),R1.norm()
    def in_target(y):
        scores = old.moe.gate(encode(old,y))
        return int(scores.max()-scores[0,j]<.5)
    row = dict(old_c1=float(u/a),new_c1=float(v/b),old_num=float(u),new_num=float(v),
               old_denom=float(a),new_denom=float(b),denom_ratio=float(b/a),
               old_in_target=in_target(y0),new_in_target=in_target(y1),
               shift_distance=float((y1-y0).norm()),delta_norm=float(delta.norm()),
               closure=float((sum(parts.values())-delta).norm()),denom_c1=float(u*(1/b-1/a)))
    # Signed projections on the change and the adjusted residual, with zero axes defined as zero.
    def unit(t):
        return t/t.norm() if t.norm()>0 else torch.zeros_like(t)
    change,final = unit(delta),unit(R1)
    # Polarization makes the three scalar contributions sum to (||R1||-||R0||)/||T1||.
    axis = (R1+R0)/((u+v)*b) if u+v>0 else torch.zeros_like(R0)
    for k,m in parts.items():
        projection = (m*change).sum()
        row[k+'_norm'] = float(m.norm())
        row[k+'_proj'] = float(projection)
        row[k+'_perp'] = float((m-projection*change).norm())
        row[k+'_new_proj'] = float((m*final).sum())
        row[k+'_c1'] = float((m*axis).sum())
    row['c1_closure'] = abs(row['new_c1']-row['old_c1']-row['denom_c1']-
                             sum(row[k+'_c1'] for k in parts))
    return row


@torch.inference_mode(False)
@torch.no_grad()
def decompose(raw,adjusted,tracks):
    """Return old and new worst directed endpoints, or [] for no temporal switches.

    Indices are zero-based. The edge starts at frame 'edge' of track 'track'.
    Each C1 change is evaluated at that same endpoint, in that same direction.
    """
    if tracks.ndim!=3 or not all(tracks.shape) or not torch.isfinite(tracks).all():
        raise ValueError('Expected finite tracks [trajectory,time,D].')
    models = [copy.deepcopy(m).eval().double() for m in (raw,adjusted)]
    x = tracks.double()
    def scores(m):
        s = torch.cat([m.moe.gate(encode(m,u)) for u in x.flatten(0,1).split(512)])
        return s.unflatten(0,x.shape[:2])
    s = scores(models[0])
    if not torch.isfinite(s).all() or not torch.allclose(s,scores(models[1]),rtol=1.e-10,atol=1.e-12):
        raise ValueError('Expected unchanged finite gate scores.')
    owner = s.argmax(2)
    a,b = torch.where(owner[:,:-1]!=owner[:,1:])
    if not len(a):
        return []
    pairs = torch.stack((owner[a,b],owner[a,b+1]),1).sort(1).values
    # Axes are edge, endpoint, direction, and old/new model.
    ratios = x.new_empty((len(a),2,2,2))
    for i,j in pairs.unique(dim=0).tolist():
        index = torch.where((pairs[:,0]==i)&(pairs[:,1]==j))[0]
        for ids in index.split(256):
            pts = torch.stack((x[a[ids],b[ids]],x[a[ids],b[ids]+1]),1).flatten(0,1)
            for direction,(src,dst) in enumerate(((i,j),(j,i))):
                codes = []
                for k,model in enumerate(models):
                    z,_,T,R = _frame(model,src,dst,pts)
                    codes.append(z)
                    value = torch.linalg.matrix_norm(R)/torch.linalg.matrix_norm(T)
                    ratios[ids,:,direction,k] = value.reshape(-1,2)
                if not torch.allclose(*codes,rtol=1.e-10,atol=1.e-12):
                    raise ValueError('Expected fixed source coordinates.')
    if not torch.isfinite(ratios).all():
        raise ValueError('Nonfinite C1 or zero source derivative.')

    result = []
    for k,winner in enumerate(('old','new')):
        index,side = divmod(int(ratios[...,k].argmax()),4)
        endpoint,direction = divmod(side,2)
        track,edge = int(a[index]),int(b[index])
        frame = edge+endpoint
        i,j = pairs[index].tolist()
        if direction:
            i,j = j,i
        logits = s[track,frame]
        both = logits.max()-logits[[i,j]].min()<.5
        detail = _detail(*models,i,j,x[track,frame:frame+1])
        result.append(dict(winner=winner,switches=len(a),track=track,edge=edge,endpoint=endpoint,
                           frame=frame,source=i,target=j,in_both=int(both),**detail))
    return result
