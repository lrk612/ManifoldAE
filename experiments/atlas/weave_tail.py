"""Separate unrouteable frames from unresolved physical collisions. Evaluation only."""
import numpy as np
import torch
from scipy.spatial import cKDTree

from echo_gate import cycle
from echo_probe import diagnose
from flow_witness import segment
from report import rows,table
from slope_fit import OUT,arguments,digest,key
from slope_pairs import observations
from verify import encode
from weave_fit import prepare,scores,small
from weave_flow import TEST as FLOW
from weave_study import TEST


def threshold(s,r,k,theta):
    """First larger smooth-cost coefficient that ejects k at either endpoint."""
    _,a,u = theta
    diff = s[:,[k]]-s+.5
    if (diff<=0).any():
        return float(a)
    slope = u*(small(r[:,[k]])-small(r))
    if (slope>0).any():
        return float(a+(diff[slope>0]/slope[slope>0]).amin())
    return None


def pair(error,s,k,risk,theta):
    e = torch.maximum(error[0,:,None],error[1,None,:])
    distinct = e.clone().fill_diagonal_(torch.inf)
    best = float(distinct.min())
    i,j = divmod(int(distinct.argmin()),len(e))
    u,v = s.argmax(1)
    good = error<=.05
    held = bool(((s.amax(1)-s[:,k])<.5).all())
    return dict(best=best,i=i,j=j,choices=int((distinct<=.05).sum()),
                accurate_choices=int((distinct<=.025).sum()),
                alternatives_a=int(good[0].sum()-int(good[0,k])),
                alternatives_b=int(good[1].sum()-int(good[1,k])),
                winner_a=int(u),winner_b=int(v),selected=float(e[u,v]),shared=int(held),
                original=int(u==v==k),error_a=float(error[0,k]),error_b=float(error[1,k]),
                risk_a=float(risk[0,k]),risk_b=float(risk[1,k]),alpha=float(theta[1]),
                need=threshold(s,risk,k,theta))


def replay(args,tracks,net,w,scale,radius,theta,measure):
    for row in rows(OUT/'weaveUnion'/key(*args)/'cases.csv'):
        if row['success']!='1' or float(row['restart_distance'])<=.05:
            continue
        i,j,k = (int(row[c]) for c in ('first','second','expert'))
        raw = np.stack([segment(TEST,n,True)(float(row['restart_'+t])) for n,t in [(i,'u'),(j,'v')]])
        x = torch.from_numpy((raw-tracks.mean)/tracks.sd)@tracks.projection
        p,_,error,_,risk = diagnose(net,x,w,scale,radius)
        result = pair(error,scores(p,risk,theta),k,risk,theta)
        if str(result['shared'])!=row['wide_U'] or str(result['original'])!=row['wide_A']:
            raise ArithmeticError('Different physical membership at the restarted root')
        near,rank = measure(x)
        yield dict(test_seed=TEST,expert=k,first=i,second=j,distance=row['restart_distance'],
                   near_a=near[0],near_b=near[1],rank_a=rank[0],rank_b=rank[1],**result)


def support(x,reference,radius):
    tree = cKDTree(x.numpy())
    dist = lambda v:tree.query(v.cpu().numpy(),k=1)[0]/float(radius)
    sorted_dist = np.sort(dist(reference))
    def measure(v):
        d = dist(v)
        return d,np.searchsorted(sorted_dist,d,side='right')/len(reference)
    return measure


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial,device='cuda'):
    args = name,data_seed,seed,mode,trial
    stem = key(*args)
    folder = OUT/tag/stem
    if name!='lorenz' or folder.exists():
        raise ValueError(folder)
    ds,net,w,scale,radius,params = prepare(args)
    theta = params['wide']
    train = ds.high.contiguous().double()
    meta = dict(stem=stem,name=name,data_seed=data_seed,seed=seed,phase=mode,trial=trial,
                observations=digest(ds.high),weight=digest(w))
    coarse = observations(ds,TEST)
    points = coarse.original.flatten(0,1)
    measure = support(train,points,radius)
    cases = [dict(**meta,**v) for v in replay(args,coarse,net,w,scale,radius,theta,measure)]
    summary,failures = [],[]
    data = [(TEST,1,coarse,points)]
    fine = observations(ds,FLOW)
    data.append((FLOW,16,fine,None))
    net.to(device)
    w,theta = w.to(device),theta.to(device)
    for split,grid,tracks,x in data:
        refpath = 'weaveFlow' if grid>1 else 'weaveStudy'
        ref, = [v for v in rows(OUT/refpath/stem/'summary.csv')
                if v['policy']=='wide' and v.get('grid','1')==str(grid)]
        miss = int(ref['unavailable'])
        bad = int(ref['bad' if grid>1 else 'after_bad'])
        measure = support(train,tracks.original.flatten(0,1),radius) if grid>1 else measure
        # Only localize failures already counted by the independent scans.
        n0 = len(failures)
        if bad:
            if grid>1:
                x = tracks.grid(grid).flatten(0,1).to(device)@tracks.projection.to(device)
            per = len(x)//10
            for block,v in enumerate(x.split(1024)):
                v = v.to(device)
                h = encode(net,v)
                dh,y = cycle(net.autoencoder,net.moe.experts,h)
                risk = (dh@w).norm(dim=-1)
                s = scores(net.moe.gate(h),risk,theta)
                error = (y-v[:,None]).norm(dim=-1)/float(radius)
                owner = s.argmax(1)
                ids = torch.where(error.gather(1,owner[:,None])[:,0]>.05)[0]
                if not len(ids):
                    continue
                dist,rank = measure(v[ids])
                for pos,i in enumerate(ids.tolist()):
                    path,frame = divmod(block*1024+i,per)
                    k = int(owner[i])
                    failures.append(dict(**meta,test_seed=split,grid=grid,path=path,frame=frame/grid,
                                         owner=k,selected=float(error[i,k]),risk=float(risk[i,k]),
                                         best=float(error[i].min()),available=int((error[i]<=.05).sum()),
                                         nearest=float(dist[pos]),rank=float(rank[pos])))
        g = failures[n0:]
        if len(g)!=bad or sum(v['available']==0 for v in g)!=miss:
            raise ArithmeticError((split,bad,miss,len(g)))
        summary.append(dict(**meta,test_seed=split,grid=grid,n=ref['n'],bad=bad,unavailable=miss,
                            checked=len(g),beyond95=sum(v['rank']>=.95 for v in g)))
    folder.mkdir(parents=True,exist_ok=False)
    for label,group in [('summary',summary),('cases',cases),('failures',failures)]:
        if group:
            table(folder/(label+'.csv'),group)


if __name__=='__main__':
    p = arguments()
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
