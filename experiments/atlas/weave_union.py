"""Let every gate face identical chart/interval pairs, including partial crossings."""
import torch

from chart_boundary import segments
from crossing_probe import refine
from echo_gate import cycle
from join_collision import brackets
from report import table
from sector_split_eval import band
from slope_fit import OUT,arguments,digest,key
from slope_pairs import observations
from span_flow import lineage
from verify import encode
from weave_fit import POLICIES,prepare,scores
from weave_study import TEST


def read(net,w,x,params):
    def block(v):
        h = encode(net,v)
        dh,_ = cycle(net.autoencoder,net.moe.experts,h)
        risk = (dh@w).norm(dim=2)
        prior = net.moe.gate(h)
        return h,torch.stack([scores(prior,risk,t) for t in params.values()],1)
    return tuple(torch.cat(v) for v in zip(*(block(t) for t in x.split(512))))


def screens(native,quarters):
    # native: paths x frames x policies x charts. quarters adds three
    # internal probes per frame interval, never connecting different paths.
    n,t = native.shape[:2]
    available = native[:,:-1]&native[:,1:]
    partial = native[:,:-1]|native[:,1:]|quarters.reshape(n,t-1,3,*native.shape[2:]).any(2)
    lengths = torch.arange(n*t).reshape(n,t)[:,:-1]
    return available,lengths,partial.any(2)


def counts(ids):
    n = len(ids)
    return dict(segments=n,pairs=n*(n-1)//2-int((ids.diff()==1).sum()))


def intersections(net,w,params,tracks,h,k,ids,allowed,radius):
    encoder = net.moe.experts[k].encoder
    n = tracks.size(1)
    seeds = list(brackets(ids,encoder(h),n))
    candidates = []
    if not seeds:
        return 0,candidates
    pairs,starts = map(torch.cat,zip(*seeds))
    for idx,s in zip(pairs.split(512),starts.split(512)):
        data = segments(tracks,idx.flatten()//n,idx.flatten()%n)
        x,t,ok,diff = refine(lambda a:encoder(encode(net,a)),data,s,'hermite')
        distance = (x[::2]-x[1::2]).norm(dim=1)/radius
        _,logits = read(net,w,x,params)
        u = (logits.amax(-1)-logits[:,:,k]<.5).reshape(len(t),2,-1).all(1)
        a = (logits.argmax(-1)==k).reshape(len(t),2,-1).all(1)
        for j in torch.where(ok&(distance>1.e-5)&u.any(1))[0].tolist():
            i1,i2 = idx[j].tolist()
            r = dict(expert=k,first=i1,second=i2,u=float(t[j,0]),v=float(t[j,1]),
                     code_gap=float(diff[j]),distance=float(distance[j]))
            for i,p in enumerate(params):
                r[p+'_screen'] = int(allowed[i1,i] and allowed[i2,i])
                r[p+'_U'] = int(u[j,i])
                r[p+'_A'] = int(a[j,i])
            candidates.append(r)
    return len(pairs),candidates


def reduce_pairs(candidates,p,zone,*,screen=False,ode=False):
    # Retain the largest separation within each parent and time-interval pair.
    merged = {}
    for r in candidates:
        if not r[p+'_'+zone] or (screen and not r[p+'_screen']):
            continue
        key = r['parent'],r['first'],r['second']
        d = float(r['restart_distance' if ode else 'distance'])
        merged[key] = max(d,merged.get(key,0.))
    return merged


def tally(roots,confirmed):
    for p in POLICIES:
        for zone in ('A','U'):
            old = reduce_pairs(roots,p,zone,screen=True)
            new = reduce_pairs(roots,p,zone)
            real = reduce_pairs(confirmed,p,zone,ode=True)
            severe = {k for k,d in new.items() if d>.05}
            initial = {k for k,d in reduce_pairs(roots,'metric',zone).items() if d>.05}
            yield dict(policy=p,domain=zone,ordinary=len(old),ordinary_over05=sum(d>.05 for d in old.values()),
                       union=len(new),over05=len(severe),over10=sum(d>.1 for d in new.values()),
                       worst=max(new.values(),default=0.),added=len(new.keys()-old.keys()),
                       kept=len(initial&severe),lost=len(initial-severe),introduced=len(severe-initial),
                       confirmed=len(real),confirmed_over05=sum(d>.05 for d in real.values()),
                       confirmed_over10=sum(d>.10 for d in real.values()),maximum=max(real.values(),default=0.))


def select(roots):
    # Include a buffer around the audit threshold, and tail witnesses for every arm.
    chosen = {i for i,r in enumerate(roots) if r['distance']>=.045}
    for p in POLICIES:
        for domain in ('A','U'):
            use = [i for i,r in enumerate(roots) if r[p+'_'+domain]]
            chosen.update(sorted(use,key=lambda i:-roots[i]['distance'])[:2])
    return [roots[i] for i in sorted(chosen)]


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial):
    from weave_physical import verify
    args = name,data_seed,seed,mode,trial
    folder = OUT/tag/key(*args)
    if name!='lorenz' or folder.exists():
        raise ValueError(folder)
    ds,net,w,scale,radius,params = prepare(args)
    tracks = observations(ds,TEST)
    x = tracks.original
    h,v = read(net,w,x.flatten(0,1),params)
    q = tracks.grid(4)[:,:-1].reshape(len(x),x.size(1)-1,4,-1)[:,:,1:]
    _,v1 = read(net,w,q.flatten(0,2)@tracks.projection,params)
    def support(s):
        return band(s.flatten(0,1)).reshape_as(s)
    available,index,union = screens(support(v).unflatten(0,x.shape[:2]),support(v1))
    segments0 = torch.zeros_like(v,dtype=torch.bool)
    segments0[index] = available
    meta = dict(name=name,stem=key(*args),data_seed=data_seed,seed=seed,phase=mode,trial=trial,
                observations=digest(ds.high),weight=digest(w),test_seed=TEST,tracks=digest(x))
    parent = lineage(net.moe.gate,v.size(-1))
    roots,checks,detail = [],[],[]
    for k,j in enumerate(parent.tolist()):
        ids = index[union[:,:,k]]
        n,hits = intersections(net,w,params,x,h,k,ids,segments0[:,:,k],radius)
        roots.extend(dict(parent=j,**r) for r in hits)
        detail.append(dict(**meta,expert=k,parent=j,**counts(ids),chords=n,retained=len(hits)))
    selected = select(roots)
    for k in range(len(parent)):
        cases = [r for r in selected if r['expert']==k]
        if not cases:
            continue
        outcomes = verify(net,tracks,TEST,radius,w,scale,params,k,cases)
        if len(cases)!=len(outcomes):
            raise ValueError('Unpaired ODE roots')
        for r,d in zip(cases,outcomes):
            checks.append(dict(**{f:r[f] for f in ('expert','parent','first','second','u','v','distance')},**d))
    stats = dict(segments=sum(v['segments'] for v in detail),pairs=sum(v['pairs'] for v in detail),
                 chords=sum(v['chords'] for v in detail),retained=len(roots),checked=len(checks),
                 solved=sum(r['success'] for r in checks))
    folder.mkdir(parents=True,exist_ok=False)
    table(folder/'screen.csv',detail)
    table(folder/'summary.csv',[dict(**meta,**stats,**r) for r in tally(roots,checks)])
    table(folder/'cases.csv',[dict(**meta,**r) for r in checks])


if __name__=='__main__':
    torch.set_num_threads(1)
    run(**vars(arguments().parse_args()))
