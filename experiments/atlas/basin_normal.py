"""Evaluation only: separate within-span normals from directions outside the lift."""
import torch

import topology
from origin_fit import digest
from verify import encode

DRAW = 451189


def frame(lift,basis):
    """Columns are tangent, normal within the native span, then two outside it."""
    ambient,q_dim = lift.shape
    n,dim,d = basis.shape
    if not (0<d<dim==q_dim<=ambient-2) or torch.linalg.matrix_rank(lift)!=q_dim:
        raise ValueError('Expected a full-rank lift and nonempty normal spaces')
    # For a nonisometric lift Q R, orthogonalize R B before completing the basis.
    q,r = torch.linalg.qr(lift)
    local = torch.linalg.qr(r@basis,mode='complete').Q
    rng = torch.Generator().manual_seed(DRAW)
    w = torch.randn((n,ambient,2),generator=rng,dtype=lift.dtype)
    outside = torch.linalg.qr(w-q@(q.T@w)).Q
    return torch.cat((q@local,outside),dim=2)


@torch.no_grad()
def measure(net,name):
    """RMS Euclidean JVP norm per input direction, with the clean winner fixed."""
    native,basis = topology._mesh(name,4096 if name=='circle' else 64)[:2]
    ds = topology.ManifoldDataset(name,high_dim=64,seed=getattr(net,'data_seed',1))
    projection = torch.from_numpy(ds.projection_matrix)
    lift = projection.double()
    x = torch.from_numpy(native)@lift.T
    vectors = frame(lift,torch.from_numpy(basis))
    d,q = basis.shape[-1],lift.size(1)
    owner = torch.cat([net.moe.gate(encode(net,p)).argmax(1) for p in x.split(512)])
    row = dict(n=len(x),d=d,q_dim=q,n_dim=q-d,w_dim=x.size(1)-q,w_probes=vectors.size(2)-q,
               draw=DRAW,projection=digest(projection),observations=digest(x),
               directions=digest(vectors),owners=digest(owner))
    # Differentiate with respect to clean x, including the factor .99 in encode().
    energy = x.new_zeros(2,vectors.size(2))
    error = x.new_zeros(())
    for k in owner.unique().tolist():
        expert = net.moe.experts[k]
        def branch(p):
            h = encode(net,p)
            return h,net.autoencoder.decode(expert(h)[0])

        for ids in torch.where(owner==k)[0].split(256):
            v = vectors[ids].mT
            # A one-point final block would leave a zero stride for forward AD.
            points = x[ids].repeat_interleave(v.size(1),dim=0)
            _,(dh,dy) = torch.func.jvp(branch,(points,),(v.flatten(0,1),))
            for total,jvp in zip(energy,(dh,dy)):
                total.add_(jvp.unflatten(0,v.shape[:2]).square().sum((0,2)))
            error += (dy.view_as(v)[:,:d]-v[:,:d]).square().sum()
    if not torch.isfinite(energy).all() or (energy[:,:d].sum(1)<=0).any():
        raise ArithmeticError('Nonfinite gain or undefined normal-to-tangent ratio')
    for label,total in zip(('h','hard'),energy):
        for axis,g in zip(('t','n','w'),(total[:d],total[d:q],total[q:])):
            gain = float((g.mean()/len(x)).sqrt())
            row[f'{label}_{axis}_gain'] = gain
            if axis!='t':
                row[f'{label}_{axis}_ratio'] = gain/row[label+'_t_gain']
    row['hard_t_error'] = float((error/(len(x)*d)).sqrt())
    return row
