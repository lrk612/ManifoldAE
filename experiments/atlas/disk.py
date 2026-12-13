"""Clip every PL chart and test global injectivity on its closed mesh.

Both logits and chart coordinates are interpolated on the same native
triangulation, including faces with no selected vertices. For a triangulated
disk, consistent nonsingular face maps and an embedded boundary imply global
injectivity by planar degree (every interior preimage has the same sign).
This is a numerical test of the interpolant, not a continuous-network proof.
"""
import argparse
import csv

import numpy as np
import shapely
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from pilot import OUT, SHAPES, load
from topology import ManifoldDataset, _mesh, _components, _cross


def _clip(values):
    """Clip a simplex in barycentric coordinates against all gate differences."""
    dim = len(values)
    if dim == 2:
        left, right = values
        moving = left != right
        roots = -left[moving]/(right[moving]-left[moving])
        lo = max(0., roots[left[moving]<right[moving]].max(initial=0.))
        hi = min(1., roots[left[moving]>right[moving]].min(initial=1.))
        if lo>hi or np.any((~moving) & (left<0)):
            return []
        return np.array([[1-lo,lo],[1-hi,hi]]) if hi>lo else np.array([[1-lo,lo]])

    poly = np.eye(3)
    for inequality in values[:,values.min(0)<0].T:
        gap = poly @ inequality
        out = []
        for i,g in enumerate(gap):
            prev = gap[i-1]
            if (prev<0<g) or (g<0<prev):
                out.append((g*poly[i-1]-prev*poly[i])/(g-prev))
            if g>=0:
                out.append(poly[i])
        if not out:
            return []
        poly = np.array(out)
    return poly


def _cut(simplices, values, z):
    """Join cuts by source edge ID. Never merge vertices by latent proximity."""
    full = (values.min(1)[simplices]>=0).all(1)
    may = np.ones(len(simplices),dtype=bool)
    for g in values.T:
        may &= (g[simplices]>=0).any(1)
    extra, seams, fragments = [], {}, []
    isolated, lines = set(), set()
    uncertain = 0
    for face in simplices[may & ~full]:
        poly = _clip(values[face])
        if not len(poly):
            continue
        ids = []
        for b in poly:
            act = np.flatnonzero(b>0)
            if len(act)==1:
                idx = face[act[0]]
            else:
                idx = len(z)+len(extra)
                if len(act)==2 and len(face)==3:
                    # A chart can occupy a middle segment of an edge, with two cuts.
                    i,j = sorted(act,key=lambda p:face[p])
                    cuts = seams.setdefault((face[i],face[j]),[])
                    idx = next((u for t,u in cuts if abs(b[j]-t)<1e-11),idx)
                    if idx==len(z)+len(extra):
                        cuts.append((b[j],idx))
                        uncertain += int(len(cuts)>2)
                if idx==len(z)+len(extra):
                    extra.append(b @ z[face])
            ids.append(int(idx))
        if len(set(ids))<len(ids):
            uncertain += 1
            continue
        if len(ids)==1:
            isolated.add(ids[0])
        elif len(face)==2:
            fragments.append(ids)
        elif len(ids)==2:
            lines.add(tuple(sorted(ids)))
        else:
            fragments.extend([ids[0],ids[j-1],ids[j]] for j in range(2,len(ids)))
    pieces = simplices[full]
    if fragments:
        pieces = np.vstack((pieces,fragments))
    if extra:
        z = np.vstack((z,extra))
    if isolated:
        uncertain += len(isolated.difference(pieces.ravel()))
    if lines:
        for i in range(3):
            lines.difference_update(map(tuple,np.sort(pieces[:,[i,(i+1)%3]],1)))
        uncertain += len(lines)
    return pieces, z, uncertain, len(extra)


def _boundary_contacts(edges,z,eps):
    """Nonincident contacts include tangencies and coincidences at endpoints."""
    if not len(edges):
        return 0
    points = z[edges]
    segments = shapely.linestrings(points)
    boxes = shapely.box(*(points.min(1)-eps).T,*(points.max(1)+eps).T)
    a,b = shapely.STRtree(segments).query(boxes)
    a,b = a[a<b],b[a<b]
    adj = (edges[a,:,None]==edges[b,None,:]).any((1,2))
    far = shapely.distance(segments[a[~adj]],segments[b[~adj]]) <= eps
    # Incident segments may only meet at their common endpoint.
    doubled = shapely.relate_pattern(segments[a[adj]],segments[b[adj]],'1********')
    return int(far.sum()+doubled.sum())


def _surface_checks(tri,z,eps):
    a,b,c = z[tri].transpose(1,0,2)
    area = _cross(b-a,c-a)
    length = np.maximum.reduce([np.linalg.norm(q,axis=1) for q in (b-a,c-b,a-c)])
    flat = np.count_nonzero(abs(area)<=eps*length)
    ends = np.roll(tri,-1,1)
    encoded = np.minimum(tri,ends)*len(z)+np.maximum(tri,ends)
    codes,inv,count = np.unique(encoded,return_inverse=True,return_counts=True)
    inv = inv.reshape(tri.shape)
    edges = np.stack(divmod(codes,len(z)),1)
    boundary = edges[count==1]
    vertices = np.unique(tri)
    rim,degree = np.unique(boundary,return_counts=True)
    components = _components(edges,vertices)
    loops = _components(boundary,rim)
    euler = len(vertices)-len(edges)+len(tri)

    # Each undirected edge has one node per endpoint. Connect two such nodes
    # around each corner. Each vertex link must be a single path or cycle.
    node = 2*inv+(tri>ends)
    links = csr_matrix((np.ones(node.size,'b'),
                       (node.ravel(),(np.roll(node,1,1)^1).ravel())),
                       shape=(2*len(edges),)*2)
    split = connected_components(links,directed=False,return_labels=False)-len(vertices)
    manifold = not split and (count<=2).all() and (degree==2).all()
    disk = manifold and components==1 and euler==1 and loops==1

    # Use latent orientation on each face to direct edges. Interior orientations
    # must cancel even at a reversed gluing or a sphere triangulation seam.
    sign = np.sign(area)[:,None]*np.sign(ends-tri)
    balance = np.bincount(inv.ravel(),weights=sign.ravel())
    folds = np.count_nonzero((count==2) & (balance!=0))
    contacts = _boundary_contacts(boundary,z,eps)
    return components,euler,loops,int(split),int(flat),int(folds),contacts,bool(disk)


def _arc_checks(edges,z,eps):
    vertices,degree = np.unique(edges,return_counts=True)
    components = _components(edges,vertices)
    ends = np.count_nonzero(degree==1)
    disk = components==1 and ends==2 and (degree<=2).all()
    dz = z[edges[:,1],0]-z[edges[:,0],0]
    flat = np.count_nonzero(abs(dz)<=eps)
    balance = np.bincount(edges.ravel(),weights=np.stack([np.sign(dz),-np.sign(dz)],1).ravel())
    folds = np.count_nonzero((degree==2)&(balance[vertices]!=0))
    return components,len(vertices)-len(edges),int(ends),0,int(flat),int(folds),0,bool(disk)


def check(simplices,logits,z,k,margin):
    """A uses margin zero. The clipped closure of U uses positive margin."""
    if margin<0 or not np.isfinite(logits).all() or not np.isfinite(z).all():
        raise ValueError('Expected finite data and nonnegative margin')
    values = logits[:,[k]]-logits+margin
    pieces,xy,uncertain,cuts = _cut(simplices,values,z)
    if not len(pieces) and not uncertain:
        return None
    eps = 1e-12*max(np.ptp(xy[np.unique(pieces)],axis=0).max() if len(pieces) else 0.,1e-12)
    if not len(pieces):
        result = (0,0,0,0,0,0,0,False)
    elif pieces.shape[1]==2:
        result = _arc_checks(pieces,xy,eps)
    else:
        result = _surface_checks(pieces,xy,eps)
    comp,euler,rims,split,flat,folds,contacts,disk = result
    return dict(expert=k,margin=margin,pieces=len(pieces),cuts=cuts,components=comp,
                euler=euler,boundaries=rims,split_links=split,uncertain=uncertain,
                degenerate=flat,folds=folds,contacts=contacts,disk=int(disk and not uncertain),
                pl_pass=int(disk and not (uncertain or flat or folds or contacts)))


@torch.no_grad()
def evaluate(net,name,n=128,margin=.5,*,seed=1):
    if getattr(net,'data_seed',seed)!=seed:
        raise ValueError('Chart and observation projections differ')
    mesh = _mesh(name,n*n if name=='circle' else n)
    simplices = mesh[2] if name=='circle' else mesh[4]
    pr = ManifoldDataset(name,high_dim=64,seed=seed).projection_matrix
    x = torch.from_numpy(mesh[0]@pr.T)
    logits,z = [],[]
    for points in x.split(2048):
        h = net.autoencoder.encode(.99*points,points.new_full((len(points),1),.99))
        logits.append(net.moe.gate(h))
        z.append(torch.stack([e.encoder(h) for e in net.moe.experts],1))
    logits,z = torch.cat(logits).numpy(),torch.cat(z).numpy()
    rows = []
    for domain,m in [('A',0.),('U',margin)] if margin else [('A',0.)]:
        for k in range(logits.shape[1]):
            row = check(simplices,logits,z[:,k],k,m)
            if row is not None:
                rows.append(dict(name=name,n=n,domain=domain,**row))
    return rows


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('--names',nargs='+',choices=SHAPES,default=SHAPES)
    p.add_argument('--n',type=int,default=128)
    p.add_argument('--margin',type=float,default=.5)
    cfg = p.parse_args()
    torch.set_num_threads(1)
    root = OUT/cfg.tag
    for name in cfg.names:
        model = load(name,cfg.tag).double().eval()
        rows = evaluate(model,name,cfg.n,cfg.margin)
        path = root/f'disk_{name}_{cfg.n}_{cfg.margin:g}.csv'
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        for domain in ('A','U'):
            results = [r for r in rows if r['domain']==domain]
            if results:
                print(name,domain,'active',len(results),'pass',sum(r['pl_pass'] for r in results),
                      'failed',[r for r in results if not r['pl_pass']],flush=True)
