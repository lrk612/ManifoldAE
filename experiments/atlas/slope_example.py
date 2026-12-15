"""Diagnose whether any pair of existing experts can separate two held-out states."""
import numpy as np
import torch

from echo_eval import install
from flow_witness import segment,train_stats
from report import rows,table
from sector_split_eval import band,readout
from slope_fit import OUT,arguments,digest,key,restore,source
from verify import encode


def distinct(errors,allowed):
    """Minimum worst error with distinct assignments; an oracle for evaluation only."""
    if errors.shape!=allowed.shape or errors.shape[0]!=2 or not errors.isfinite().all():
        raise ValueError('Expected two states')
    e = errors.masked_fill(~allowed,torch.inf)
    worst = torch.maximum(e[0,:,None],e[1,None,:])
    worst.fill_diagonal_(torch.inf)
    if not torch.isfinite(worst).any():
        return None,-1,-1
    i,j = divmod(int(worst.argmin()),e.size(1))
    return float(worst[i,j]),i,j


def curve(net,x,k,radius):
    # Preserve the distance at the crossing in a plane spanned by its chord and a tangent.
    mid = x.size(1)//2
    a,b = x[:,mid]
    u = (b-a)/(b-a).norm()
    v = x[0,mid+1]-x[0,mid-1]
    v = v-u.dot(v)*u
    if v.norm()<1.e-10:
        raise ValueError('Degenerate physical plane')
    plane = torch.stack((u,v/v.norm()),1)
    h = encode(net,x.flatten(0,1))
    z = net.moe.experts[k].encoder(h)
    y = net.autoencoder.decode(net.moe.experts[k].decoder(z))
    scores = net.moe.gate(h)
    for i,(p,q,r,s) in enumerate(zip(x.flatten(0,1),z,y,scores)):
        src = (p-(a+b)/2)@plane/radius
        dst = (r-(a+b)/2)@plane/radius
        branch,index = divmod(i,x.size(1))
        yield dict(branch=branch,index=index,offset=(index-mid)/100,
                   owner=int(s.argmax()),in_band=int(s.max()-s[k]<.5),
                   x1=float(src[0]),x2=float(src[1]),z1=float(q[0]),z2=float(q[1]),
                   y1=float(dst[0]),y2=float(dst[1]))


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial):
    args = name,data_seed,seed,mode,trial
    stem = key(*args)
    folder = OUT/tag/stem
    previous = OUT/'slopeJPair'/(stem+'_all')
    cases = [r for r in rows(previous/'contacts.csv')
             if r['update']=='firm' and r['confirmed_top']=='1']
    if len(cases)!=2:
        raise ValueError((stem,len(cases)))
    folder.mkdir(parents=True,exist_ok=False)
    ds = source(name,data_seed)
    mean,sd = ds.stats if hasattr(ds,'stats') else train_stats(ds)
    projection = torch.from_numpy(ds.projection_matrix.T).double()
    results,curves,all_errors = [],[],[]
    models = {}
    for arm in ('base','anchor','firm'):
        model = restore(args,arm)
        info = install(model,ds.high.contiguous().double(),'metric')
        models[arm] = model,info
    for c in cases:
        k = int(c['expert'])
        meta = dict(stem=stem,data_seed=data_seed,seed=seed,trial=trial,test_seed=451195,
                    expert=k,first=int(c['first']),second=int(c['second']))
        def sample(side,fraction):
            index = meta[side]
            path = segment(451195,index,True)
            t = float(c[fraction])+np.arange(-25,26)/100
            # Never extrapolate the restarted ODE solution beyond its own interval.
            state = np.stack([path(q) if 0<=q<=1 else segment(451195,index,False)(q) for q in t])
            return torch.from_numpy((state-mean)/sd)@projection
        series = torch.stack([sample('first','restart_u'),sample('second','restart_v')])
        points = series[:,25]
        for arm,(net,info) in models.items():
            radius = info['radius']
            h,s,err,_ = readout(net,points,1./radius)
            active = band(s)
            gap = net.moe.experts[k].encoder(h).diff(dim=0).norm()
            dist = float((points[0]-points[1]).norm()/radius)
            a,b = s.argmax(1).tolist()
            if abs(dist-float(c['restart_distance']))>1.e-7:
                raise ArithmeticError('Changed normalization')
            key0 = dict(**meta,weight=info['weight'],point=digest(points),update=arm)
            if arm=='firm':
                if not (a==b==k and gap<1.e-10 and info['weight']==c['weight']):
                    raise ValueError('Nonreproducible collision')
                curves.extend(dict(**key0,**row) for row in curve(net,series,k,radius))
            best,i,j = distinct(err,torch.ones_like(active))
            constrained,m,n = distinct(err,active)
            results.append(dict(**key0,k=s.size(1),distance=dist,gap=float(gap),
                    left=a,right=b,shared=int(active[:,k].all()),
                    error_a=float(err[0,a]),error_b=float(err[1,b]),
                    best=best,i=i,j=j,restricted=constrained,m=m,n=n))
            for t in range(s.size(1)):
                all_errors.append(dict(**key0,chart=t,err_a=float(err[0,t]),err_b=float(err[1,t]),
                      gap_a=float(s[0].max()-s[0,t]),gap_b=float(s[1].max()-s[1,t])))
    for label,group in [('summary',results),('lines',curves),('errors',all_errors)]:
        table(folder/(label+'.csv'),group)


if __name__=='__main__':
    torch.set_num_threads(1)
    run(**vars(arguments().parse_args()))
