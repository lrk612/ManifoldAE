"""Fit a single nonnegative increment in the score penalty using training observations."""
import numpy as np
import torch

from echo_edges import build
from echo_gate import Echo,cycle,fit,penalty
from echo_probe import account,diagnose
from report import rows,table
from sector_split_eval import band
from slope_fit import OUT,arguments,digest,key,restore,source
from slope_pairs import contacts,observations,segment,verify_cases
from span_flow import lineage
from verify import encode

FRESH = 451197
POLICIES = ('metric','gain','rank')


def scores(prior,risk,policy,beta):
    if policy=='rank':
        return -(risk/.0125).square()
    if policy not in ('metric','gain'):
        raise ValueError(policy)
    return prior-(beta if policy=='gain' else 1.)*penalty(risk)


class Calibrated(Echo):
    def forward(self,h):
        delta,_ = cycle(self.base,self.branches,h)
        return scores(self.prior(h),(delta@self.weight).norm(dim=-1),self.policy,self.beta)


@torch.no_grad()
def calibrate(prior,risk,error):
    """Project the score distribution onto accurate experts, then fit one coefficient."""
    if prior.shape!=risk.shape or prior.shape!=error.shape or prior.ndim!=2:
        raise ValueError('Mismatched gate responses')
    p = penalty(risk)
    old = prior-p
    eligible = error<=.025
    # If no expert is accurate, preserve the original probability distribution.
    keep = eligible|~eligible.any(1,keepdim=True)
    target = old.masked_fill(~keep,-torch.inf).softmax(1)
    def grad(beta):
        return float(((target-(prior-beta*p).softmax(1))*p).sum())+beta-1.
    def value(beta):
        return float(-(target*(prior-beta*p).log_softmax(1)).sum())+.5*(beta-1.)**2
    lo = hi = 1.
    if grad(1.)<0:
        while grad(hi)<0:
            hi *= 2.
        for _ in range(48):
            mid = (lo+hi)/2
            if grad(mid)<0:
                lo = mid
            else:
                hi = mid
    if not np.isfinite(value(hi)) or value(hi)>value(1.)+1.e-9:
        raise ArithmeticError('Nonconvex calibration result')
    return dict(beta=hi,loss0=value(1.),loss1=value(hi),available=int(eligible.any(1).sum()),
                train_bad=int((error.gather(1,old.argmax(1,keepdim=True))>.025).sum()))


def probes(tracks,stem):
    # Held-out physical roots are only read after fitting the penalty.
    folder = OUT/'slopeJPair'/(stem+'_all')
    hits = [v for v in rows(folder/'contacts.csv') if v['update']=='firm' and v['confirmed_top']=='1']
    for v in hits:
        u = segment(451195,int(v['first']),True)(float(v['restart_u']))
        z = segment(451195,int(v['second']),True)(float(v['restart_v']))
        x = torch.from_numpy((np.stack([u,z])-tracks.mean)/tracks.sd)@tracks.projection
        yield dict(expert=int(v['expert']),first=int(v['first']),second=int(v['second']),point=digest(x)),x


def replay(net,x,k,w,scale,radius,beta):
    prior,y,e,_,risk = diagnose(net,x,w,scale,radius)
    for policy in POLICIES:
        s = scores(prior,risk,policy,beta)
        a,b = s.argmax(1).tolist()
        yield dict(policy=policy,left=a,right=b,shared=int(band(s)[:,k].all()),
                   original=int(a==b==k),different=int(a!=b),
                   accurate=int(max(e[0,a],e[1,b])<=.05),error_a=float(e[0,a]),error_b=float(e[1,b]),
                   risk_a=float(risk[0,k]),risk_b=float(risk[1,k]),
                   margin_a=float(s[0].max()-s[0,k]),margin_b=float(s[1].max()-s[1,k]))


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial):
    args = name,data_seed,seed,mode,trial
    stem = key(*args)
    dest = OUT/tag/stem
    dest.mkdir(parents=True,exist_ok=False)
    ds = source(name,data_seed)
    train = ds.high.contiguous().double()
    net = restore(args,'firm')
    w,scale,radius = fit(net,train)
    a,_,errors,_,risk = diagnose(net,train,w,scale,radius)
    params = calibrate(a,risk,errors)
    meta = dict(name=name,stem=stem,data_seed=data_seed,seed=seed,phase=mode,trial=trial,
                weight=digest(w),observations=digest(ds.high),**params)
    print(stem,params,flush=True)
    lorenz = name=='lorenz'
    if lorenz:
        tracks = observations(ds,FRESH)
        points = tracks.original.flatten(0,1)
        parent = lineage(net.moe.gate,net.moe.n_experts)
        if mode=='diffusion':
            fixed = [dict(**meta,**site,**r) for site,x in probes(tracks,stem)
                     for r in replay(net,x,site['expert'],w,scale,radius,params['beta'])]
            table(dest/'fixed.csv',fixed)
    else:
        import disk
        mesh = disk._mesh(name,192)
        points = torch.from_numpy(mesh[0]@ds.projection_matrix.T)
    prior,y,e,_,risk = diagnose(net,points,w,scale,radius)
    evaluate = build(points,10 if lorenz else 0)
    gate = net.moe.gate = Calibrated(net,w,scale,'metric')
    gate.beta = params['beta']
    h = torch.cat([encode(net,u) for u in points.split(1024)])
    if not lorenz:
        z = torch.stack([m.encoder(h) for m in net.moe.experts],1).numpy()
    summary,details = [],[]
    for policy in POLICIES:
        gate.policy = policy
        s = scores(prior,risk,policy,gate.beta)
        torch.testing.assert_close(gate(h[:256]),s[:256],atol=1.e-8,rtol=1.e-8)
        soft,hard = account(points,y,s,radius)
        info = dict(**meta,policy=policy,test_seed=FRESH if lorenz else 0,states=digest(points))
        metrics = evaluate(e,prior-penalty(risk),s)
        if lorenz and policy!='rank':
            stats,hits = contacts(net,h,s,tracks.original,parent,1./float(radius))
            verify_cases(net,tracks,1./float(radius),FRESH,hits)
            details.extend(dict(**info,**v) for v in hits)
            metrics.update(**stats,checked=len(hits),confirmed=sum(v['confirmed'] for v in hits),
                           confirmed_top=sum(v['confirmed_top'] for v in hits))
        if not lorenz:
            for region,margin in [('A',0.),('U',.5)]:
                for k in range(s.size(1)):
                    row = disk.check(mesh[4],s.numpy(),z[:,k],k,margin)
                    if row is None:
                        row = dict(expert=k,pl_pass=0)
                    details.append(dict(**info,domain=region,**row))
        summary.append(dict(**info,**metrics,soft=soft,hard=hard))
        print(policy,hard,metrics['after_switches'],metrics['after_band_components'],flush=True)
    table(dest/'summary.csv',summary)
    if details:
        table(dest/('contacts.csv' if lorenz else 'mesh.csv'),details)


if __name__=='__main__':
    torch.set_num_threads(1)
    run(**vars(arguments().parse_args()))
