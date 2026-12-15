"""Paired held-out noise probes. Isolate the score change at fixed input and fixed adapter."""
from copy import deepcopy
import torch

from echo_eval import install,verify,model,key,arguments,source,checkpoint,calibrated,network
from echo_gate import cycle,penalty
from echo_probe import TEST,OUT,slug,heldout,table,digest
from echo_time import temper,calibrate,timed_weights


def comparison(atlas,w,xt,t,clean,r):
    h = atlas.autoencoder.encode(xt,t)
    base = atlas.autoencoder.backbone
    gate = atlas.moe.gate
    if hasattr(gate,'prior'):
        gate = gate.prior
    logits = gate(h)
    dh,y = cycle(base,atlas.moe.experts,h)
    cost = penalty((dh@w).norm(dim=-1))
    records = []
    for label,adjust in [('prior',0.),('constant',cost),('tempered',temper(cost,t))]:
        s = logits-adjust
        top = s.argmax(1)
        g = timed_weights(s,t)
        soft = (y*g[:,:,None]).sum(1)
        hard = y[torch.arange(len(y)),top]
        def error(p):
            return float(((p-clean).square().sum(1).mean()).sqrt()/r)
        records.append(dict(policy=label,changed=int((top!=logits.argmax(1)).sum()),
                            confidence=float(g.amax(1).mean()),soft=error(soft),hard=error(hard),
                            occupied=int(top.unique().numel())))
    return records


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,base,device='cuda'):
    if (name,mode,base)!=('lorenz','diffusion','refined'):
        raise ValueError('Expected a refined Lorenz diffusion model')
    out = OUT/tag/slug(name,data_seed,seed,mode,base)
    ds = source(name,data_seed)
    # Estimate the metric once. The clean branches are the same in both arms.
    parent,trial = network(name,data_seed,seed,mode,base)
    echo = deepcopy(parent)
    meta = install(echo,ds.high.contiguous().double(),'metric')
    start = model(OUT/'basinFit'/key(name,data_seed,seed,mode,0),name,device,initial=True)
    ck = checkpoint(name,data_seed,seed,mode)
    a = calibrated(ds,ck,start,echo.float().to(device),data_seed,seed,device,timed=True)
    w = a.atlas.moe.gate.weight
    b = calibrate(ds,start,parent.float().to(device),ck,w,seed,device)
    if a.switch_time!=b.switch_time:
        raise ValueError('Different clocks')
    out.mkdir(exist_ok=False,parents=True)
    meta.update(name=name,data_seed=data_seed,seed=seed,trial=trial,switch=a.switch_time,
                **verify(a,ds.high[:256].to(device)))
    test = ds.high[:256].double()
    meta.update({'independent_'+k:v for k,v in verify(deepcopy(a).cpu().double(),test,True).items()})
    obs = heldout(ds,TEST)[:,::4].flatten(0,1).float()
    noise = torch.randn(obs.shape,generator=torch.Generator().manual_seed(451191))
    meta.update(observations=digest(obs),noise=digest(noise),n=len(obs),test_seed=TEST)
    clean = obs.to(device)
    records = []
    for time in ((a.switch_time+.99)/2,.95,.98,.99):
        if time<a.switch_time:
            raise ValueError('Invalid probe')
        xt = (time*obs+(1.-time)*noise).to(device)
        t = xt.new_full((len(xt),1),time)
        for control,model0 in [('constant',a),('tempered',b)]:
            group = comparison(model0.atlas,w,xt,t,clean,meta['radius'])
            records.extend(dict(**meta,adapter=control,time=time,**g) for g in group)
    table(out/'noise.csv',records)


if __name__=='__main__':
    p = arguments()
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
