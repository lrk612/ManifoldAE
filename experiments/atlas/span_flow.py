"""Physical Lorenz switch audit. Only the evaluator sees the continuous ODE."""
import numpy as np
import torch

from basin_fit import arguments,key
from chart_boundary import branches
from echo_gate import cycle,fit,penalty,Echo
from echo_hold import FRESH
from echo_probe import OUT,digest,network,slug,source
from flow_witness import TIMES,rhs,train_stats,trajectory
from report import rows,table
from verify import encode


LEVELS = (1,4,8,16)


class Tracks:
    """A shared dense solution, using the training scale and observation matrix."""
    def __init__(self,ds,seed):
        self.mean,self.sd = ds.stats if hasattr(ds,'stats') else train_stats(ds)
        self.projection = torch.from_numpy(ds.projection_matrix.T).double()
        self.paths = [trajectory(seed,k) for k in range(10)]
        state = (np.stack([p.y.T for p in self.paths])-self.mean)/self.sd
        # Match the cast *before* projection in flow_test.heldout.
        self.original = (torch.from_numpy(state).float()@self.projection.float()).double()

    def grid(self,n):
        t = TIMES[0]+np.arange((len(TIMES)-1)*n+1)*(.01/n)
        raw = np.stack([p.sol(t).T for p in self.paths])
        return torch.from_numpy((raw-self.mean)/self.sd)

    def at(self,path,frame,velocity=False):
        # Frame numbers are fractional offsets from t=20. No Hermite surrogate.
        t = TIMES[0]+.01*frame.numpy()
        raw = np.empty((len(path),3))
        for k,p in enumerate(self.paths):
            take = path.numpy()==k
            if take.any():
                raw[take] = p.sol(t[take]).T
        x = torch.from_numpy((raw-self.mean)/self.sd)@self.projection
        if velocity:
            v = torch.from_numpy(rhs(0.,raw.T).T/self.sd)@self.projection
            return x,v
        return x


def lineage(gate,k):
    # Compose both rounds of refinement, including children of children.
    ids = torch.arange(k)
    while hasattr(gate,'parents'):
        p = gate.parents.cpu()
        if len(p)!=k or not torch.equal(p[:gate.k],torch.arange(gate.k)) or not ((p>=0)&(p<gate.k)).all():
            raise ValueError('Invalid parent map')
        ids,k,gate = p[ids],gate.k,gate.original
    return ids


def read(net,blocks,w,radius):
    # Share every expert forward pass between the prior and metric gates.
    data = []
    for x in blocks:
        h = encode(net,x)
        a = net.moe.gate(h)
        delta,y = cycle(net.autoencoder,net.moe.experts,h)
        b = a-penalty((delta@w).norm(dim=-1))
        data.append((a,b,(y-x[:,None]).norm(dim=-1)/radius))
    values = tuple(torch.cat(col) for col in zip(*data))
    if not all(t.isfinite().all() for t in values):
        raise ArithmeticError('Invalid model response')
    return values


def inspect(scores,err,parents):
    """Every edge belongs to exactly one path. Test both winners at both ends."""
    win = scores.argmax(2)
    mask = scores.amax(2,keepdim=True)-scores<.5
    good = mask & (err<=.05)
    bad = err.gather(2,win[...,None])>.05
    left,right = win[:,:-1],win[:,1:]
    switch = left!=right
    child = switch & (parents[left]==parents[right])
    inside = (mask[:,:-1].gather(2,right[...,None]) & mask[:,1:].gather(2,left[...,None])).squeeze(2)
    worst = torch.maximum(err[:,:-1],err[:,1:]).gather(2,torch.stack((left,right),2)).amax(2)
    fail = worst>.05
    counts = dict(n=win.numel(),edges=switch.numel(),points=mask.sum(),bad=bad.sum(),
                  covered=good.any(2).sum(),overlap=(mask.sum(2)>1).sum(),
                  double_ok=(good.sum(2)>1).sum(),unavailable=(err.amin(2)>.05).sum(),
                  switches=switch.sum(),inside=(switch&inside).sum(),fail=(switch&fail).sum(),
                  parent_switches=(switch&~child).sum(),child_switches=child.sum(),
                  parent_fail=(switch&~child&fail).sum(),child_fail=(child&fail).sum(),
                  all_fail=fail.sum())
    return {k:int(v) for k,v in counts.items()},win,fail


def brackets(win):
    """Solve each unique bracket once. Preserve compound and hidden switches."""
    fine = win[:,:-1]!=win[:,1:]
    index,records,levels = {},[],{}
    for n in LEVELS:
        stride = LEVELS[-1]//n
        count = fine.reshape(len(win),-1,stride).sum(2)
        sampled = win[:,::stride]
        switch = sampled[:,:-1]!=sampled[:,1:]
        ids = []
        for a,j in torch.stack(torch.where(switch),1).tolist():
            i = j*stride
            # A unique visible transition in this interval has the same bracket
            # at all resolutions. Multiple transitions need a separate root.
            l,r = i,i+stride
            if count[a,j]==1:
                l += int(torch.where(fine[a,l:r])[0][0])
                r = l+1
            loc = a,l,r
            if loc not in index:
                index[loc] = len(records)
                records.append((a,l,r,int(win[a,l]),int(win[a,r])))
            ids.append(index[loc])
        levels[n] = (torch.tensor(ids,dtype=torch.long),dict(
            hidden=int(count[~switch].sum()),compound=int((switch&(count>1)).sum()),
            missed=int(fine.sum()-switch.sum())))
    return torch.tensor(records,dtype=torch.long).reshape(-1,5),levels


def locate(tracks,score,items):
    """Bisect score crossings in ODE time and reject ties hidden by another chart."""
    path,lo,hi,src,dst = items.T
    lo,hi = lo.double()/LEVELS[-1],hi.double()/LEVELS[-1]
    pair = torch.stack((src,dst),1)
    for _ in range(38):
        mid = (lo+hi)*.5
        a,b = score(tracks.at(path,mid)).gather(1,pair).T
        lo,hi = torch.where(a>b,mid,lo),torch.where(a>b,hi,mid)
    frame = (lo+hi)*.5
    x,v = tracks.at(path,frame,True)
    s = score(x)
    a,b = s.gather(1,pair).T
    error = (a-b).abs()
    excess,third = (s-torch.maximum(a,b)[:,None]).max(1)
    if not s.isfinite().all() or error.max()>1.e-8 or (v.norm(dim=1)<=0).any():
        raise ArithmeticError('Unresolved ODE switch')
    return x,v,frame,error,torch.where(excess>1.e-8,third,-1)


def ties(net,tracks,gate,parents,radius,items):
    def score(x):
        return gate(encode(net,x))
    records = []
    for b in items.split(512):
        if not len(b):
            continue
        path,lo,hi,src,dst = b.T
        x,v,t,eq,third = locate(tracks,score,b)
        speed = v.norm(dim=1)
        direction = v/speed[:,None]
        y,dy = branches(net,x,b[:,3:],direction)
        error = (y-x[:,None]).norm(dim=2)/radius
        # Unit tangent JVP, as in chord_seams. Also retain physical speed.
        vals = dict(path=path,lo16=lo,hi16=hi,frame=t,src=src,dst=dst,eq_error=eq,
                    parent_src=parents[src],parent_dst=parents[dst],third=third,
                    left=error[:,0],right=error[:,1],tie_side=error.amax(1),
                    tie_gap=(y[:,0]-y[:,1]).norm(dim=1)/radius,speed=speed,
                    velocity_gap=(dy[:,0]-dy[:,1]).norm(dim=1),
                    velocity_error=(dy-direction[:,None]).norm(dim=2).amax(1))
        records.extend(dict(zip(vals,row)) for row in zip(*(a.tolist() for a in vals.values())))
    return records


def summarize(records,ids):
    visible = [i for i in ids.tolist() if records[i]['third']==-1]
    row = dict(valid=len(visible),interrupted=len(ids)-len(visible),
               tie_fail=sum(records[i]['tie_side']>.05 for i in visible))
    for field in ('tie_side','tie_gap','velocity_gap','velocity_error'):
        if visible:
            vals = np.array([records[i][field] for i in visible])
            row[field+'_max'] = vals.max()
            row[field+'_p95'] = np.quantile(vals,.95)
            row[field+'_id'] = visible[int(vals.argmax())]
    return row


def audit(net,tracks,parents,w,scale,radius,ref):
    metric = Echo(net,w,scale,'metric')
    x = tracks.original
    if ref['observations']!=digest(x) or ref['weight']!=digest(w):
        raise ValueError('Different observations or metric from echoHold')
    a,b,e = read(net,x.flatten(0,1).split(512),w,radius)
    coarse = []
    for s,prefix in [(a,'before_'),(b,'after_')]:
        row,win,_ = inspect(s.view(*x.shape[:2],-1),e.view(*x.shape[:2],-1),parents)
        for k in ('covered','overlap','double_ok','bad','points','switches','inside','fail'):
            if row[k]!=int(ref[prefix+k]):
                raise ValueError('Different original count: '+prefix+k)
        coarse.append(win)
    native = tracks.grid(LEVELS[-1])
    torch.testing.assert_close(native[:,::LEVELS[-1]]@tracks.projection,x,atol=2.e-6,rtol=2.e-6)
    blocks = (p@tracks.projection for p in native.flatten(0,1).split(512))
    prior,corrected,err = [p.reshape(*native.shape[:2],-1) for p in read(net,blocks,w,radius)]
    identity = digest(native)
    output,summary = [],[]
    previous = {}
    for arm,gate,s,old in [('prior',net.moe.gate,prior,coarse[0]),('metric',metric,corrected,coarse[1])]:
        win = s.argmax(2)
        items,levels = brackets(win)
        records = ties(net,tracks,gate,parents,radius,items)
        labels = [[] for _ in records]
        for n,(ids,info) in levels.items():
            for i in ids.tolist():
                labels[i].append(str(n))
            stride = LEVELS[-1]//n
            row,owner,fail = inspect(s[:,::stride],err[:,::stride],parents)
            if row['switches']!=len(ids):
                raise ValueError('Inconsistent physical switch count')
            row.update(arm=arm,grid=n,states=identity,rounding_changes=int((win[:,::16]!=old).sum()),
                       **info,**summarize(records,ids))
            if arm=='prior':
                previous[n] = owner,fail
            else:
                original,bad = previous[n]
                row.update(changed=int((original!=owner).sum()),rescued=int((bad&~fail).sum()),
                           damaged=int((~bad&fail).sum()))
            summary.append(row)
        output.extend(dict(arm=arm,id=i,levels=' '.join(labels[i]),**v) for i,v in enumerate(records))
    return summary,output


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial):
    if name!='lorenz':
        raise ValueError('Lorenz trajectories only')
    stem = key(name,data_seed,seed,mode,trial)
    dest = OUT/tag/stem
    if dest.exists():
        raise FileExistsError(dest)
    net,selected = network(name,data_seed,seed,mode,'refined')
    if trial!=selected:
        raise ValueError('Wrong stress trial')
    parents = lineage(net.moe.gate,net.moe.n_experts)
    ck = torch.load(OUT/'basinRefine'/stem/'final.pth',map_location='cpu',weights_only=True)
    if ck['parents']!=parents.tolist():
        raise ValueError('Refinement ancestry changed')
    ds = source(name,data_seed)
    w,scale,r = fit(net,ds.high.contiguous().double())
    reference = OUT/'echoHold'/(slug(name,data_seed,seed,mode,'refined')+'.csv')
    ref, = [row for row in rows(reference) if int(row['test_seed'])==FRESH and row['arm']=='metric']
    if int(ref['trial'])!=trial:
        raise ValueError('Different reference trial')
    summary,events = audit(net,Tracks(ds,FRESH),parents,w,scale,r,ref)
    common = dict(name=name,data_seed=data_seed,seed=seed,phase=mode,trial=trial,test_seed=FRESH,
                  stem=stem,weight=ref['weight'],observations=ref['observations'])
    dest.mkdir(parents=True,exist_ok=False)
    if events:
        table(dest/'ties.csv',[dict(**common,**v) for v in events])
    meta = dict(radius=float(r),k=len(parents),parents=' '.join(map(str,parents.tolist())))
    table(dest/'summary.csv',[dict(**common,**meta,**row) for row in summary])


if __name__=='__main__':
    torch.set_num_threads(1)
    run(**vars(arguments().parse_args()))
