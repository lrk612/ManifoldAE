"""Where do secondary components occur? Restrict the same observed graph per chart."""
import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from echo_probe import diagnose
from pilot import neighbors
from report import table
from slope_fit import OUT,arguments,digest,key
from slope_pairs import observations
from weave_fit import prepare,scores
from weave_study import TEST


def components(adj,mask):
    ids = np.flatnonzero(mask)
    if not len(ids):
        return [],ids
    _,labels = connected_components(adj[ids][:,ids],directed=False)
    sizes = np.bincount(labels)
    return sorted(sizes.tolist(),reverse=True),ids[labels!=sizes.argmax()]


def partitions(s):
    gap = s.amax(1,keepdim=True)-s
    top = torch.arange(s.size(1))==s.argmax(1,keepdim=True)
    return dict(A=top.numpy(),U=(gap<.5).numpy())


def graphs(x):
    count = 32
    links = neighbors(x,count).numpy()
    for k in (8,16,32):
        j = links[:,:k].ravel()
        i = np.arange(len(x)).repeat(k)
        yield k,csr_matrix((np.ones(len(j)),(i,j)),shape=(len(x),len(x)))


def measure(adj,before,after,err,old,new,owner):
    # Each point can belong to several candidate charts; classify memberships.
    for k,(a,b) in enumerate(zip(before.T,after.T)):
        _,past = components(adj,a)
        sizes,off = components(adj,b)
        if not sizes:
            yield dict(expert=k,parts=0,points=0,off=0)
            continue
        shared = np.intersect1d(off,past,assume_unique=True)
        added = off[~a[off]]
        retained = off[a[off]]
        difference = new.max(1).values[off]-new[off,k]
        row = dict(expert=k,parts=len(sizes),points=sum(sizes),off=len(off),
                   main=sizes[0],second=sizes[1] if len(sizes)>1 else 0,
                   same=len(shared),new=len(added),demoted=len(retained)-len(shared),
                   small=sum(t for t in sizes[1:] if t<=3),
                   bad=int((err[off,k]>.05).sum()),changed=int((old[off]!=owner[off]).sum()))
        if len(off):
            i = off[int(err[off,k].argmax())]
            row.update(index=int(i),max_error=float(err[i,k]),mean_error=float(err[off,k].mean()),
                       mean_gap=float(difference.mean()),prev_owner=int(old[i]),owner=int(owner[i]))
        yield row


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial):
    args = name,data_seed,seed,mode,trial
    folder = OUT/tag/key(*args)
    if name!='lorenz' or folder.exists():
        raise ValueError(folder)
    ds,net,w,scale,radius,params = prepare(args)
    tracks = observations(ds,TEST)
    x = tracks.original.flatten(0,1)
    p,_,e,_,r = diagnose(net,x,w,scale,radius)
    old = scores(p,r,params['metric'])
    base = partitions(old)
    meta = dict(name=name,stem=key(*args),data_seed=data_seed,seed=seed,phase=mode,trial=trial,
                weight=digest(w),observations=digest(ds.high),test_seed=TEST,states=digest(x))
    records = []
    for neighbors_count,adj in graphs(x):
        for policy,theta in params.items():
            new = scores(p,r,theta)
            for zone,mask in partitions(new).items():
                info = dict(**meta,neighbors=neighbors_count,policy=policy,domain=zone)
                rows = measure(adj,base[zone],mask,e,old.argmax(1),new,new.argmax(1))
                records.extend(dict(**info,**row) for row in rows)
    folder.mkdir(parents=True,exist_ok=False)
    table(folder/'parts.csv',records)


if __name__=='__main__':
    torch.set_num_threads(1)
    run(**vars(arguments().parse_args()))
