"""Transfer the training-only Quarter split to analytic surfaces at K=2d."""
import argparse
from copy import deepcopy
from itertools import product
from pathlib import Path

import torch

import learn
from ability_fit import train_gate
from chord_margin import labels
from join_train import fit
from origin_charts import read
from origin_fit import digest
from pilot import OUT,load,prepare,save_state
from report import rows,table
from sector_split import expand,targets,teach

SURFACES = ('klein','torus','sphere','mobius')
MODES = ('diffusion','clean')
ARMS = ('continue','axis','quarter')


def location(tag,name,mode,seed):
    if not tag or Path(tag).is_absolute() or '..' in Path(tag).parts or not Path(tag).parts:
        raise ValueError('Use a relative experiment tag')
    if name not in SURFACES or mode not in MODES:
        raise ValueError((name,mode))
    return OUT/tag/name/mode/f's{seed}'


def model(folder,name,arm,device='cpu'):
    ck = torch.load(folder/f'{arm}.pth',map_location=device,weights_only=True)
    if (ck['name'],ck['arm'],ck['mode'],f"s{ck['seed']}")!=(name,arm,folder.parent.name,folder.name):
        raise ValueError('Wrong model')
    if 'source_arm' in ck:
        source = location(ck['source'],name,ck['mode'],ck['seed'])
        if source==folder or ck['source_arm'] not in ('quarter','difference'):
            raise ValueError('Invalid parent model')
        net = model(source,name,ck['source_arm'],device)
    else:
        net = load(name,str((folder/'initial').relative_to(OUT)),device)
    expand(net,ck['parents'])
    net.load_state_dict(ck['model'])
    return net.eval().requires_grad_(False)


def train(tag,name,mode,seed,device):
    folder = location(tag,name,mode,seed)
    ck = read('originP1',name,mode,seed,1)
    x = prepare(name,1)[1]
    if x.shape!=(5000,64) or digest(x)!=ck['meta']['observations']:
        raise ValueError('Mismatched Phase 1 observations')
    folder.mkdir(parents=True,exist_ok=False)
    initial = str((folder/'initial').relative_to(OUT))
    cfg = learn.arguments([initial,name,'--endpoint-only','--device',device,
                           '--seed',str(seed),'--align','.5','--factor','2'])
    # Same projection and unordered observations in clean and diffusion arms.
    learn.train(name,cfg,initial=ck['model'],observations=(x,None,2))
    base = load(name,initial,device).requires_grad_(False)
    if base.moe.n_experts!=4 or any(not torch.equal(v.cpu(),ck['model'][k])
            for k,v in base.autoencoder.state_dict().items() if not k.startswith('decoder.')):
        raise ValueError('Wrong capacity or changed Phase 1 encoder')
    x = x.to(device).contiguous()
    gate = train_gate(base,x,seed,'set',.05)
    first = fit(base,x,seed,'difference')
    if gate['new']!=first['gate'] or gate['observations']!=digest(x):
        raise ValueError('Gate or observations changed')
    h,teachers,screen = targets(base,x,fallback=.25)
    extra = {r['expert'] for r in screen if r.get('extra',0)}
    table(folder/'screen.csv',screen)
    print(name,mode,seed,'Quarter parents',list(teachers),'additional',sorted(extra),flush=True)
    records = []
    for arm in ('difference',)+(ARMS if teachers else ()):
        parents = list(teachers) if arm in ('axis','quarter') else []
        net,info = base,first
        if arm!='difference':
            net = deepcopy(base)
            if parents:
                teach(net,h,labels(teachers,extra,arm),'branch',seed)
            info = fit(net,x,seed,'difference')
        if (info['observations']!=ck['meta']['observations'] or info['steps']!=first['steps']
                or net.moe.n_experts!=4+len(parents)):
            raise ValueError('Inconsistent data, steps or parents')
        meta = dict(name=name,mode=mode,seed=seed,data_seed=1,arm=arm)
        save_state(folder/f'{arm}.pth',dict(**meta,parents=parents,model=net.state_dict()))
        other = model(folder,name,arm,device)
        torch.testing.assert_close(other.state_dict(),net.state_dict(),atol=0,rtol=0)
        records.append(dict(**meta,k=net.moe.n_experts,initial_steps=cfg.steps,
                            gate_steps=gate['steps'],head_steps=2000 if parents else 0,
                            selected=len(teachers),added=len(extra),**info))
    table(folder/'training.csv',records)


def overlap_distances(x,faces,z):
    """Maximal source separation for each positive-area, nonincident PL overlap.

    On the intersection polygon both inverse maps are affine. The norm of their
    difference attains a maximum at a vertex. This is a mesh diagnostic only.
    """
    import numpy as np
    import shapely
    from topology import _cross,_interior

    def inverse(t,p,q):
        b,c = t[:,1]-t[:,0],t[:,2]-t[:,0]
        r = q-t[:,0]
        w = np.stack((_cross(r,c),_cross(b,r)),1)/_cross(b,c)[:,None]
        return p[:,0]+(w[:,:,None]*(p[:,1:]-p[:,:1])).sum(1)

    if not len(faces):
        return
    t = z[faces]
    faces = faces[_cross(t[:,1]-t[:,0],t[:,2]-t[:,0])!=0]
    xy = z[faces]
    boxes = shapely.box(*xy.min(1).T,*xy.max(1).T)
    tree = shapely.STRtree(boxes)
    for start in range(0,len(faces),1024):
        a,b = tree.query(boxes[start:start+1024])
        a += start
        keep = (a<b)&~(faces[a,:,None]==faces[b,None,:]).any((1,2))
        a,b = a[keep],b[keep]
        good = _interior(xy[a],xy[b])&_interior(xy[b],xy[a])
        a,b = a[good],b[good]
        if not len(a):
            continue
        poly = shapely.intersection(shapely.polygons(xy[a]),shapely.polygons(xy[b]))
        q,j = shapely.get_coordinates(poly,return_index=True)
        p,r = [inverse(xy[i[j]],x[faces[i[j]]],q) for i in (a,b)]
        dist = np.full(len(a),-1.)
        np.maximum.at(dist,j,np.linalg.norm(p-r,axis=1))
        if not np.isfinite(dist).all() or (dist<0).any():
            raise ValueError('Unresolved PL overlap')
        yield dist


@torch.no_grad()
def measure(net,name,n):
    import numpy as np
    from scipy.sparse import csr_matrix
    from origin_geometry import geometry
    from sector_split_eval import components
    import topology

    stats = geometry(net,name,1,n)
    mesh = topology._mesh(name,n)
    pr = topology.ManifoldDataset(name,high_dim=64,seed=1).projection_matrix
    lab,mask,z,_ = topology._encode(net,*mesh[:2],pr,.5)
    # Preserve 64-D distances using the small Gram matrix of the fixed projection.
    p = pr.astype(float)
    x = mesh[0]@np.linalg.cholesky(p.T@p)
    x /= np.sqrt(((x-x.mean(0))**2).sum(1).mean())
    adj = csr_matrix((np.ones(len(mesh[2])),mesh[2].T),shape=(len(x),len(x)))
    charts = []
    for domain,m in [('A',lab[:,None]==np.arange(mask.shape[1])),('U',mask)]:
        part = []
        for k in np.flatnonzero(m.any(0)):
            valid = m[:,k]
            count,largest = components(adj,torch.from_numpy(valid))
            faces = mesh[4][valid[mesh[4]].all(1)]
            row = dict(domain=domain,expert=k,vertices=int(valid.sum()),components=count,
                       outside_largest=int(valid.sum())-largest,simplices=len(faces),
                       overlap_pairs=0,over10=0,distance=0.)
            if stats[domain+'_overlap_pairs']:
                for dist in overlap_distances(x,faces,z[:,k]):
                    row['overlap_pairs'] += len(dist)
                    row['over10'] += int((dist>.10).sum())
                    row['distance'] = max(row['distance'],float(dist.max()))
            part.append(row)
        for key in ('vertices','components','simplices','overlap_pairs','outside_largest','over10'):
            total = sum(r[key] for r in part)
            if stats.setdefault(domain+'_'+key,total)!=total:
                raise ValueError(f'Mesh mismatch in {key}')
        stats[domain+'_distance'] = max(r['distance'] for r in part)
        stats[domain+'_disconnected'] = sum(r['components']>1 for r in part)
        charts.extend(part)
    return stats,charts


def audit_arm(job):
    folder,name,mode,seed,r = job
    torch.set_num_threads(1)
    arm = r['arm']
    net = model(folder,name,arm).double()
    if net.moe.n_experts!=int(r['k']) or net.data_seed!=1:
        raise ValueError('Wrong projection or capacity')
    summary,detail = [],[]
    for n in (96,192):
        stats,charts = measure(net,name,n)
        meta = dict(name=name,mode=mode,seed=seed,data_seed=1,arm=arm)
        summary.append(dict(**meta,**stats))
        detail.extend(dict(**meta,grid=n,**row) for row in charts)
        print(name,mode,seed,arm,n,stats['hard'],stats['U_over10'],flush=True)
    return summary,detail


def audit(tag,name,mode,seed,workers=1):
    folder = location(tag,name,mode,seed)
    paths = [folder/f'{key}.csv' for key in ('geometry','charts')]
    if any(p.exists() for p in paths):
        raise FileExistsError(folder)
    training = rows(folder/'training.csv')
    expected = ('difference',)+(ARMS if int(training[0]['selected']) else ())
    if 'source_arm' in training[0]:
        expected = ('continue','axis','island')
    if (tuple(r['arm'] for r in training)!=expected or
            any(len({r[k] for r in training})!=1 for k in ('observations','steps','selected','added'))):
        raise ValueError('Incomplete or unpaired comparison')
    jobs = [(folder,name,mode,seed,r) for r in training]
    if workers>1 and len(jobs)>1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(workers,len(jobs))) as pool:
            results = list(pool.map(audit_arm,jobs))
    else:
        results = list(map(audit_arm,jobs))
    for i,dest in enumerate(paths):
        table(dest,[row for result in results for row in result[i]])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--dataset',nargs='+',choices=SURFACES,default=SURFACES[:2])
    parser.add_argument('--seed',nargs='+',type=int,default=(11,17,23))
    parser.add_argument('--mode',nargs='+',choices=MODES,default=MODES)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--stage',choices=('train','audit'),default='train')
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for name,mode,seed in product(args.dataset,args.mode,args.seed):
        if args.stage=='train':
            train(args.tag,name,mode,seed,args.device)
        else:
            audit(args.tag,name,mode,seed,args.workers)
