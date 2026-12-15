"""Refine surface PL overlaps on the neural encoders. Evaluation only."""
import argparse
from itertools import product

import numpy as np
from scipy.optimize import least_squares
import shapely
import torch

from island_surface import MODES,SURFACES,location,model
from origin_witness import evaluate
from report import rows,table
from topology import ManifoldDataset,_cross,_encode,_interior,_mesh

GRID = 192


def parameters(name,n,ids,w):
    """Interpolate in a common lift, including triangles across the twisted seam."""
    if name=='sphere':
        x,y,z = w@_mesh(name,n)[0][ids]
        return np.array([np.arctan2(y,x),np.arctan2(z,np.hypot(x,y))])/np.pi/[2,1]+[0,.5]
    u = (ids//n+.5)/n
    v = (ids%n)/(n-1) if name=='mobius' else (ids%n+.5)/n
    shift = np.rint(u[0]-u)
    if name in ('mobius','klein'):
        v = np.where(shift!=0,1-v,v)
    if name!='mobius':
        v += np.rint(v[0]-v)
    return w@np.stack((u+shift,v),1)


def starts(faces,z,x,limit):
    """Retain the furthest polygon vertex per overlapping triangle pair."""
    t = z[faces]
    faces = faces[_cross(t[:,1]-t[:,0],t[:,2]-t[:,0])!=0]
    xy = z[faces]
    boxes = shapely.box(*xy.min(1).T,*xy.max(1).T)
    tree = shapely.STRtree(boxes)
    best,total = [],0
    for offset in range(0,len(xy),1024):
        a,b = tree.query(boxes[offset:offset+1024])
        a += offset
        keep = (a<b)&~(faces[a,:,None]==faces[b,None,:]).any((1,2))
        a,b = a[keep],b[keep]
        keep = _interior(xy[a],xy[b])&_interior(xy[b],xy[a])
        a,b = a[keep],b[keep]
        if not len(a):
            continue
        total += len(a)
        poly = shapely.intersection(shapely.polygons(xy[a]),shapely.polygons(xy[b]))
        q,j = shapely.get_coordinates(poly,return_index=True)
        def inverse(idx):
            p,s,t = xy[idx[j]].transpose(1,0,2)
            u,v = s-p,t-p
            h = np.stack((_cross(q-p,v),_cross(u,q-p)),1)/_cross(u,v)[:,None]
            w = np.column_stack((1-h.sum(1),h))
            return w,(w[:,:,None]*x[faces[idx[j]]]).sum(1)
        wa,p = inverse(a)
        wb,r = inverse(b)
        # Each polygon occupies consecutive rows, including its closing vertex.
        dist = np.linalg.norm(p-r,axis=1)
        ids = np.lexsort((-dist,j))
        where = ids[np.r_[True,np.diff(j[ids])!=0]]
        if len(where)!=len(a) or not np.isfinite(dist).all():
            raise ValueError('Unresolved PL overlap')
        for i in where[np.lexsort((b,a,-dist[where]))[:limit]]:
            pair = [faces[a[j[i]]],faces[b[j[i]]]]
            best.append((dist[i],np.array(pair),np.array([wa[i],wb[i]])))
        best = sorted(best,key=lambda item:-item[0])[:limit]
    return total,best


def refine(pair,read,name,domain,radius,n):
    """Fix one point, then solve for the other in a two-cell neighborhood."""
    target = read(pair[:1])[1][0]
    lo,hi = pair[1]-2/n,pair[1]+2/n
    if name in ('sphere','mobius'):
        lo[1],hi[1] = max(0.,lo[1]),min(1.,hi[1])
    sol = least_squares(lambda t:read(t[None])[1][0]-target,pair[1],bounds=(lo,hi),
                        max_nfev=40,xtol=1e-14,ftol=1e-14,gtol=1e-14)
    q = np.stack([pair[0],sol.x])
    x,z,g,y = read(q)
    def gap(a):
        return float(np.linalg.norm(a[0]-a[1]))
    distance,dz = gap(x)/radius,gap(z)
    interior = min(g)>(0 if domain=='A' else -.5)
    # Exclude the trivial diagonal solution, even when it has zero residual.
    valid = bool(interior and distance>1.e-6)
    row = dict(confirmed=int(valid and dz<1.e-10),valid=int(valid),distance=distance,
               z_distance=dz,decoded_distance=gap(y)/radius)
    for i in range(2):
        row.update({f'u{i}':q[i,0],f'v{i}':q[i,1],f'margin{i}':g[i],
                    f'error{i}':np.linalg.norm(y[i]-x[i])/radius})
    return row


def verify(net,name,lift,mesh,encoded,x,radius,chart,limit):
    k,domain = int(chart['expert']),chart['domain']
    winner,mask,z,_ = encoded
    valid = winner==k if domain=='A' else mask[:,k]
    faces = mesh[4][valid[mesh[4]].all(1)]
    total,seeds = starts(faces,z[:,k],x,limit)
    if (total!=int(chart['overlap_pairs']) or not seeds or
            not np.isclose(seeds[0][0],float(chart['distance']),rtol=1.e-8,atol=1.e-10)):
        raise ValueError('PL search disagrees with the grid audit')
    def read(q):
        return evaluate(net,q,lift,name,k)
    attempts = []
    for rank,(d,ids,w) in enumerate(seeds,1):
        q = np.stack([parameters(name,GRID,f,b) for f,b in zip(ids,w)])
        if name in ('mobius','sphere'):
            q[:,1] = q[:,1].clip(0,1)
        for start in (q,q[::-1].copy()):
            r = refine(start,read,name,domain,radius,GRID)
            attempts.append(dict(rank=rank,pl_start=d,**r))
            if r['confirmed'] or len(attempts)>=limit:
                break
        if len(attempts)>=limit:
            break
    confirmed = [r for r in attempts if r['confirmed']]
    best = (max(confirmed,key=lambda r:r['distance']) if confirmed else
            min(attempts,key=lambda r:(-r['valid'],r['z_distance'])))
    return dict(expert=k,overlap_pairs=total,pl_max=seeds[0][0],attempts=len(attempts),
                tried_pairs=rank,solved_pairs=len(confirmed),status='confirmed' if confirmed else 'unresolved',
                over10=int(best['confirmed'] and best['distance']>.10),**best)


def run(tag,name,mode,seed,limit):
    folder = location(tag,name,mode,seed)
    dest = folder/'roots.csv'
    if dest.exists():
        raise FileExistsError(dest)
    if limit<1:
        raise ValueError('A positive number of attempts is required')
    mesh = _mesh(name,GRID)
    pr = ManifoldDataset(name,high_dim=64,seed=1).projection_matrix
    lift = torch.from_numpy(pr.T).double()
    x = mesh[0]@np.linalg.cholesky(lift.numpy()@lift.numpy().T)
    radius = np.sqrt(((x-x.mean(0))**2).sum(1).mean())
    charts = [r for r in rows(folder/'charts.csv') if int(r['grid'])==GRID]
    records = []
    for row in rows(folder/'training.csv'):
        arm = row['arm']
        net,encoded = None,None
        part = []
        for domain in ('A','U'):
            group = [r for r in charts if r['arm']==arm and r['domain']==domain]
            if not group or any((r['name'],r['mode'],int(r['seed']))!=(name,mode,seed) for r in group):
                raise ValueError('Missing or mismatched chart audit')
            meta = dict(name=name,mode=mode,seed=seed,arm=arm,domain=domain,grid=GRID,
                        limit=limit,radius=radius)
            hit = [r for r in group if int(r['overlap_pairs'])]
            if not hit:
                part.append(dict(**meta,status='no_overlap',attempts=0,tried_pairs=0,
                                 solved_pairs=0,overlap_pairs=0,confirmed=0,over10=0))
            for chart in hit:
                if net is None:
                    net = model(folder,name,arm).double()
                    encoded = _encode(net,*mesh[:2],pr,.5)
                part.append(dict(**meta,**verify(net,name,lift,mesh,encoded,x/radius,radius,chart,limit)))
        found = [r for r in part if r['confirmed']]
        worst = max(found,key=lambda r:r['distance'],default=None)
        for r in part:
            records.append(dict(**r,worst_arm=int(r is worst)))
        print(name,mode,seed,arm,len(found),sum(r['attempts'] for r in part),flush=True)
    table(dest,records)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--dataset',nargs='+',choices=SURFACES,default=SURFACES[:2])
    parser.add_argument('--seed',nargs='+',type=int,default=(11,17,23))
    parser.add_argument('--mode',nargs='+',choices=MODES,default=MODES)
    parser.add_argument('--device',choices=('cpu',),default='cpu')
    parser.add_argument('--limit',type=int,default=12,help='Solver calls per overlapping chart and domain')
    args = parser.parse_args()
    torch.set_num_threads(1)
    for name,mode,seed in product(args.dataset,args.mode,args.seed):
        run(args.tag,name,mode,seed,args.limit)
