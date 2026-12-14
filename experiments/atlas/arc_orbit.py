"""Re-solve Lorenz intersections on held-out numerical orbits, without a gate filter."""
import numpy as np
import torch

from arc_search import distinct
from crossing_probe import det,solve
from flow_witness import TIMES,rhs,train_stats,trajectory
from verify import encode


def orbits(ds,seed,points,ids):
    """Check the actual split, projection and row numbering before using any roots."""
    if seed in (None,'train') or int(seed)==20261207:
        raise ValueError('Only independent Lorenz evaluation starts are allowed.')
    n = len(TIMES)
    expected = torch.arange(10*n,device=ids.device)
    if points.shape!=(10*n,64) or not torch.equal(ids,expected[expected%n<n-1]):
        raise ValueError('Expected ten complete held-out Lorenz trajectories.')
    center,scale = train_stats(ds)
    runs = [trajectory(int(seed),i) for i in range(10)]
    proj = torch.from_numpy(ds.projection_matrix.T)
    raw = np.stack([run.y.T for run in runs])
    # flow_test.heldout rounds before projection. Use double for all root solves.
    observed = torch.from_numpy(((raw-center)/scale).astype(np.float32))@proj
    torch.testing.assert_close(observed.double(),points.cpu().view_as(observed),atol=1.e-6,rtol=1.e-6)
    return runs,center,scale,proj.to(points)


def refine(net,expert,orbit,indices,t,unit):
    runs,center,scale,proj = orbit
    path,frame = np.divmod(indices.flatten().cpu().numpy(),len(TIMES))
    groups = [(run.sol,np.flatnonzero(path==i)) for i,run in enumerate(runs) if (path==i).any()]
    def code(x):
        return expert.encoder(encode(net,x))
    for step in range(7):
        times = TIMES[frame]+.01*t.flatten().cpu().numpy()
        raw = np.empty((len(times),3))
        for dense,idx in groups:
            raw[idx] = dense(times[idx]).T
        x = torch.from_numpy((raw-center)/scale).to(proj)@proj
        v = torch.from_numpy(.01*rhs(0.,raw.T).T/scale).to(proj)@proj
        z,d = torch.func.jvp(code,(x,),(v,))
        a,b = d[::2],d[1::2]
        gap = z[1::2]-z[::2]
        move,ok = solve(a,b,gap)
        if step<6:
            t = (t+torch.where(ok[:,None],move,0.)).clamp(0.,1.)
    y = net.autoencoder.decode(expert.decoder(z))
    dist = (x[::2]-x[1::2]).norm(dim=1)*unit
    decoded = (y[::2]-y[1::2]).norm(dim=1)*unit
    angle = det(a,b).abs()/(a.norm(dim=1)*b.norm(dim=1)).clamp_min(1.e-30)
    error = gap.norm(dim=1)
    ok &= (error<1.e-10)&(angle>1.e-4)&(decoded<1.e-8)&(dist>1.e-5)
    ok &= ((t>1.e-6)&(t<1.-1.e-6)).all(1)
    return ok,t,x.view(len(t),2,-1),torch.stack([error,decoded,dist],1)


@torch.no_grad()
def evaluate_orbits(net,packed,cache,ds,seed,unit):
    """Return segment pairs, orbit fractions, diagnostics and root observations."""
    points,ids,_ = packed
    if points.dtype!=torch.double or len(cache)!=len(net.moe.experts):
        raise ValueError('Expected double observations and one cache entry per expert.')
    orbit = orbits(ds,seed,points,ids)
    updated,logs,observations = [],[],[]
    for k,(expert,(pair,t)) in enumerate(zip(net.moe.experts,cache)):
        if pair.shape!=(len(t),2) or t.shape!=pair.shape or not torch.isfinite(t).all():
            raise ValueError('Invalid orbit candidates.')
        records = []
        for ij,s in zip(pair.split(1024),t.split(1024)):
            if len(ij):
                ok,q,x,stats = refine(net,expert,orbit,ids[ij],s,unit)
                records.append((ij[ok],q[ok],x[ok],stats[ok]))
        errors = [None]*4
        a,b,p = pair,t,points[:0]
        count = 0
        if records:
            a,b,p,stats = map(torch.cat,zip(*records))
            count = len(a)
            idx = distinct(a,b)
            a,b,p = a[idx],b[idx],p[idx].flatten(0,1)
            if len(a):
                err,dec,dist = stats[idx].unbind(1)
                errors = [float(v) for v in (err.max(),dec.max(),dist.min(),dist.max())]
        updated.append((a,b))
        observations.append(p)
        logs.append(dict(expert=k,starts=len(pair),converged=count,roots=len(a),
                         code_gap_max=errors[0],decoded_max=errors[1],
                         distance_min=errors[2],distance_max=errors[3]))
    return updated,logs,observations
