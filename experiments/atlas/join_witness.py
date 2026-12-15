"""Display one Lorenz chart collision. Physical dynamics are only used for auditing."""
import argparse
import numpy as np
import torch

from flow_test import heldout
from join_collision import Lorenz
from join_train import network
from pilot import OUT, prepare
from report import rows,table
from verify import encode


def choose(files):
    # Only show counterexamples in the same winning chart under both integrations.
    valid = [r for f in files for r in rows(f) if r['arm']=='difference'
             and r.get('dense_valid')==r.get('restart_valid')=='1'
             and r.get('dense_both_top')==r.get('restart_both_top')=='1'
             and all(abs(float(r['dense_'+k])-float(r['restart_'+k]))<1.e-5 for k in 'uv')]
    if not valid:
        raise ValueError('No confirmed Top1 collision')
    return max(valid,key=lambda r:float(r['restart_distance']))


def plane(x):
    """Keep the full displacement of the colliding pair along the vertical axis."""
    midpoint = x[:,0].mean(0)
    normal = torch.nn.functional.normalize(x[1,0]-x[0,0],dim=0)
    v = (x[:,-1]-x[:,1]).sum(0)
    v = v-(v@normal)*normal
    if v.norm()<1.e-12:
        raise ValueError('No transverse plotting direction')
    axis = torch.stack((v/v.norm(),normal),1)
    return midpoint,axis


@torch.no_grad()
def run(tag):
    dest = OUT/tag/'witness.csv'
    if dest.exists():
        raise FileExistsError(dest)
    case = choose([OUT/'joinContacts'/f'lorenz_{s}_contacts.csv' for s in (11,17,23)])
    seed,k = int(case['seed']),int(case['expert'])
    ds,train,*_ = prepare('lorenz',1)
    radius = float((train-train.mean(0)).square().sum(1).mean().sqrt())
    oracle = Lorenz(ds,heldout(ds).double())
    net = network('joinSplit','lorenz',seed,'difference').double()
    ids = [int(case[key]) for key in ('first','second')]
    paths,times = [],[]
    for index,key in zip(ids,('restart_u','restart_v')):
        s = np.r_[float(case[key]),np.linspace(0.,1.,101)]
        times.append(s)
        states = oracle.curve(index,True)(s).T
        paths.append((states-oracle.stats[0])/oracle.stats[1])
    x = torch.from_numpy(np.stack(paths))@oracle.pr.T
    h = encode(net,x.flatten(0,1))
    f,z = net.moe.experts[k](h)
    y = net.autoencoder.decode(f).unflatten(0,x.shape[:2])
    z = z.unflatten(0,x.shape[:2])
    score = net.moe.gate(h)
    margin = (score[:,k]-torch.cat((score[:,:k],score[:,k+1:]),1).amax(1)).reshape(x.shape[:2])
    mid,axis = plane(x)
    original,recovered = [(t-mid)@axis/radius for t in (x,y)]
    delta = (x[0,0]-x[1,0]).norm()/radius
    if not torch.isclose(delta,x.new_tensor(float(case['restart_distance'])),rtol=1.e-8,atol=1.e-10):
        raise ValueError('Sample mismatch')
    if (z[0,0]-z[1,0]).norm()>1.e-10 or (y[0,0]-y[1,0]).norm()>radius*1.e-8:
        raise ValueError('Failed to reproduce a collision')
    if (margin[:,0]<=0).any():
        raise ValueError('Point left the strict Top1 region')
    records = []
    for i in range(2):
        path,frame = divmod(ids[i],2000)
        for j,s in enumerate(times[i]):
            def xy(t):
                return t[i,j].tolist()
            p,q = xy(original)
            u,v = xy(z)
            a,b = xy(recovered)
            records.append(dict(seed=seed,expert=k,branch=i,path=path,frame=frame,root=int(j==0),
                                fraction=s,x=p,y=q,z1=u,z2=v,rx=a,ry=b,margin=float(margin[i,j]),
                                error=float((x[i,j]-y[i,j]).norm()/radius)))
    dest.parent.mkdir(exist_ok=True,parents=True)
    table(dest,records)
    print('Verified',seed,k,ids,float(delta),margin[:,0].tolist(),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
