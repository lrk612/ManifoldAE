"""Check whether a grid warning corresponds to an actual fold of a neural chart."""
import numpy as np
from scipy.optimize import brentq,root
import torch

from basin_fit import arguments,key,model
from pilot import OUT
from report import rows,table
from topology import _mesh,_encode,ManifoldDataset
from transition import _native,_features


def symmetric_pair(code,center,axes,width):
    """Fix a nonzero distance in the null direction, solve center and tilt."""
    lateral,normal = axes
    def endpoints(t):
        midpoint = center+width*t[0]*normal
        offset = width*(normal+t[1]*lateral)
        return np.stack([midpoint-offset,midpoint+offset])
    def delta(t):
        a,b = code(endpoints(t))
        return (b-a)/(2*width)
    return endpoints(root(delta,np.zeros(2),tol=1.e-10).x)


def inspect(net,name,k,q,lift,n):
    expert = net.moe.experts[k]
    def read(points):
        native = _native(name,points)
        h = _features(net,native@lift)
        logits = net.moe.gate(h)
        gap = logits[:,k]-torch.cat([logits[:,:k],logits[:,k+1:]],1).amax(1)
        return native,expert.encoder(h),gap

    def values(p):
        u = torch.tensor(p,dtype=torch.double,requires_grad=True)
        _,z,gap = read(u)
        jac = torch.stack([torch.autograd.grad(v.sum(),u,retain_graph=True)[0] for v in z.T],1)
        return jac.detach().numpy(),gap.detach().numpy()

    # Keep a single parameter frame even when the grid crosses the twisted seam.
    # Only center+offset probes with both endpoints inside the band are eligible.
    grid = np.linspace(-1.,1.,9)
    offsets = np.stack(np.meshgrid(grid,grid),-1).reshape(-1,2)/n
    p = (q[:,None,:]+offsets).reshape(-1,2)
    jac,gap = values(p)
    det = np.linalg.det(jac).reshape(-1,9,9)
    usable = (gap>-.5).reshape(det.shape)
    ids = np.arange(len(p)).reshape(det.shape)
    candidates = []
    for axis in (1,2):
        a,b = [np.take(ids,range(i,8+i),axis=axis) for i in range(2)]
        ok = usable.ravel()
        flips = (det.ravel()[a]*det.ravel()[b]<0)&ok[a]&ok[b]
        candidates.extend((min(gap[i],gap[j]),i,j) for i,j in zip(a[flips],b[flips]))
    record = dict(expert=k,probes=len(p),brackets=len(candidates),singular=0,collision=0)
    if not candidates:
        return record
    def code(v):
        return read(torch.from_numpy(v))[1].detach().numpy()
    for _,a,b in sorted(candidates,reverse=True)[:12]:
        u,v = p[a],p[b]
        def determinant(t):
            return np.linalg.det(values((u+t*(v-u))[None])[0][0])
        t = brentq(determinant,0.,1.,xtol=1.e-14)
        center = u+t*(v-u)
        J,g = values(center[None])
        _,sv,axes = np.linalg.svd(J[0])
        if g[0]<=-.5 or sv[1]>=1.e-8:
            continue
        record.update(singular=1,u=center[0],v=center[1],margin=g[0],sigma=sv[1],
                      left_det=determinant(0),right_det=determinant(1))
        for width in (.25/n,.1/n,.025/n,.005/n):
            pair = symmetric_pair(code,center,axes,width)
            if np.linalg.norm(pair-center,axis=1).max()>1/n:
                continue
            if name=='mobius' and not ((pair[:,1]>=0)&(pair[:,1]<=1)).all():
                continue
            x,z,gates = read(torch.from_numpy(pair))
            y = net.autoencoder.decode(expert.decoder(z))
            dx,dz,dy = [float((t[0]-t[1]).norm()) for t in (x@lift,z,y)]
            if float(gates.min())>-.5 and dx>1.e-5 and dz<1.e-10 and dy<1.e-8:
                record.update(collision=1,u0=pair[0,0],v0=pair[0,1],u1=pair[1,0],v1=pair[1,1],
                              x_distance=dx,z_distance=dz,decoded_distance=dy,
                              margin0=float(gates[0]),margin1=float(gates[1]),
                              both_top=int(float(gates.min())>0))
                return record
    return record


def scan(net,name,data_seed,seed,mode,trial,n):
    mesh = _mesh(name,n)
    pr = ManifoldDataset(name,high_dim=64,seed=data_seed).projection_matrix
    lift = torch.from_numpy(pr).T.double()
    _,mask,_,jac = _encode(net,*mesh[:2],pr,.5)
    records = []
    for k in range(net.moe.n_experts):
        ids = np.where(mask[:,k])[0]
        sv = np.linalg.svd(jac[ids,k],compute_uv=False)[:,-1]
        idx = ids[np.argsort(sv)[:16]]
        q = np.stack([(idx//n+.5)/n,(idx%n+.5)/n],1)
        if name=='mobius':
            q[:,1] = (idx%n)/(n-1)
            q = q[(q[:,1]>=1/n)&(q[:,1]<=1-1/n)]
        record = inspect(net,name,k,q,lift,n)
        records.append(dict(name=name,data_seed=data_seed,seed=seed,phase=mode,trial=trial,
                            grid=n,vertex_sigma_min=sv.min(),**record))
    return records


def run(tag,name,data_seed,seed,mode,trial):
    stem = key(name,data_seed,seed,mode,trial)
    folder = OUT/'basinShapes'/stem
    dest = OUT/tag/(stem+'.csv')
    if dest.exists() or name not in ('torus','klein','mobius'):
        raise ValueError(stem)
    summary, = rows(folder/'geometry.csv')
    warnings = any(int(summary[a+'_flips']) or summary[a+'_pl_active']!=summary[a+'_pl_pass']
                   for a in ('A','U'))
    if not warnings:
        return
    net = model(OUT/'basinFit'/stem,name).double()
    records = scan(net,name,data_seed,seed,mode,trial,int(summary['grid']))
    dest.parent.mkdir(exist_ok=True,parents=True)
    table(dest,records)


if __name__=='__main__':
    torch.set_num_threads(1)
    run(**vars(arguments().parse_args()))
