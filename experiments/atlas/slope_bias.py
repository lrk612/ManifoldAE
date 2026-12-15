"""Do additive measurement offsets move the same physical chart boundaries?"""
import torch

from echo_gate import Echo,cycle,fit,penalty
from report import table
from slope_dense import Dense,cached
from slope_fit import OUT,arguments,digest,key,restore,source
from slope_flow import NEW
from span_flow import inspect,lineage,locate
from verify import encode


def shifts(projection,paths,seed=9707):
    # All models see exactly the same physical test paths and bias vectors.
    x = torch.randn(paths,projection.size(1),generator=torch.Generator().manual_seed(seed),
                    dtype=projection.dtype)
    q = torch.linalg.qr(projection.T,mode='reduced').Q
    inside = (x@q)@q.T
    yield 'none',torch.zeros_like(x)
    for name,direction in [('outside',x-inside),('inside',inside),('full',x)]:
        length = direction.norm(dim=1,keepdim=True)
        if not torch.all(length>1.e-12):
            raise ValueError('Degenerate perturbation')
        yield name,.01*direction/length


def predict(net,x,bias,w,radius):
    h = encode(net,x+bias)
    delta,y = cycle(net.autoencoder,net.moe.experts,h)
    scores = net.moe.gate(h)-penalty((delta@w).norm(dim=-1))
    # Reconstruction and coverage always refer to the original physical state.
    return scores,(y-x[:,None]).norm(dim=-1)/radius


def switches(net,gate,dense,win,bias,radius):
    path,i = torch.where(win[:,1:]!=win[:,:-1])
    brackets = torch.stack((path,i,i+1,win[path,i],win[path,i+1]),1)
    events = []
    for b in brackets.split(512):
        if not len(b):
            continue
        offset = bias[b[:,0]]
        def score(x):
            return gate(encode(net,x+offset))
        x,_,frame,_,third = locate(dense,score,b)
        _,e = predict(net,x,offset,gate.weight,radius)
        side = e.gather(1,b[:,3:]).amax(1)
        for row,t,j,error in zip(b.tolist(),frame.tolist(),third.tolist(),side.tolist()):
            if j==-1:
                events.append(dict(path=row[0],src=row[3],dst=row[4],frame=t,error=error))
    return events


def compare(clean,other):
    from slope_match import match
    pairs = match(clean,other)
    if not pairs:
        raise ValueError('No matched switches')
    shift = torch.tensor([abs(clean[i]['frame']-other[j]['frame']) for i,j in pairs],dtype=torch.double)
    i,j = pairs[int(shift.argmax())]
    old,new = clean[i],other[j]
    z = len(pairs)
    stats = dict(matched=z,lost=len(clean)-z,added=len(other)-z,mean=float(shift.mean()),
                 p50=float(shift.quantile(.5)),p95=float(shift.quantile(.95)),maximum=float(shift.max()))
    example = dict(path=old['path'],src=old['src'],dst=old['dst'],frame=old['frame'],
                   shifted=new['frame'],absolute=stats['maximum'],shifted_path=new['path'],
                   shifted_src=new['src'],shifted_dst=new['dst'])
    return stats,example


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial,device='cuda'):
    args = name,data_seed,seed,mode,trial
    stem = key(*args)
    folder = OUT/tag/stem
    folder.mkdir(parents=True,exist_ok=False)
    ds = source(name,data_seed)
    tracks,native,identity = cached(ds,NEW)
    dense = Dense(tracks,torch.device(device))
    data = native.to(device)
    summary,cases = [],[]
    for arm in ('base','firm'):
        net = restore(args,arm)
        w,scale,radius = fit(net,ds.high.contiguous().double())
        k = net.moe.n_experts
        parents = lineage(net.moe.gate,k).to(device)
        net = net.to(device).eval().requires_grad_(False)
        gate = Echo(net,w.to(device),scale.to(device),'metric')
        for noise,offset in shifts(tracks.projection,len(native)):
            bias = offset.to(device)
            groups = [predict(net,p@dense.projection,bias[i],gate.weight,radius)
                      for i,seq in enumerate(data) for p in seq.split(2048)]
            scores,err = (torch.cat(a).reshape(*data.shape[:2],k) for a in zip(*groups))
            if not torch.isfinite(scores).all() or not torch.isfinite(err).all():
                raise ArithmeticError('Invalid score or distance')
            counts,win,_ = inspect(scores,err,parents)
            events = switches(net,gate,dense,win,bias,radius)
            if noise=='none':
                old,clean = events,win
            drift,case = compare(old,events)
            info = dict(name=name,stem=stem,data_seed=data_seed,seed=seed,phase=mode,trial=trial,
                        test_seed=NEW,update=arm,weight=digest(w),states=identity,k=k,
                        noise=noise,bias=digest(offset))
            hard = float(err.gather(2,win[...,None]).square().mean().sqrt())
            summary.append(dict(**info,amplitude=.01 if noise!='none' else 0.,**counts,
                        valid=len(events),interrupted=counts['switches']-len(events),
                        tie_fail=sum(r['error']>.05 for r in events),
                        changed=int((clean!=win).sum()),**drift,hard=hard))
            if noise!='none':
                cases.append(dict(**info,**case))
            print(stem,arm,noise,len(events),drift['p95'],drift['lost'],flush=True)
    table(folder/'summary.csv',summary)
    table(folder/'cases.csv',cases)


if __name__=='__main__':
    p = arguments()
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
