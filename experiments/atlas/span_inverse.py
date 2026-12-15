"""After a coordinate adjustment, relearn only the corresponding inverse maps."""
from copy import deepcopy
from pathlib import Path

import torch

import disk
from basin_fold import scan
from echo_eval import install
from echo_merge import OUT,source,starting,load,key,save_state,band,arguments
from echo_rank import probes
from echo_stress import measure as offset
from origin_fit import digest
from report import rows,table
from span_head import measure,fit,encode


@torch.no_grad()
def repair(net,obs,mask,expert,radius,steps=120):
    """Match the observations, with a soft maximum penalty outside half the tolerance."""
    z = torch.cat([net.moe.experts[expert].encoder(encode(net,x))
                   for x in obs[mask].split(1024)])
    target = obs[mask]
    decoder = net.moe.experts[expert].decoder
    decoder.requires_grad_(True)
    opt = torch.optim.LBFGS(decoder.parameters(),lr=1.,max_iter=steps,history_size=24,
                            tolerance_grad=1.e-10,tolerance_change=1.e-14,line_search_fn='strong_wolfe')

    def errors():
        return (net.autoencoder.decode(decoder(z))-target).norm(dim=1)/radius

    def objective(e):
        return e.square().mean()+4*(e-.025).relu().square().mean()

    def closure():
        opt.zero_grad(set_to_none=True)
        loss = objective(errors())
        loss.backward()
        return loss
    before = errors()
    with torch.enable_grad():
        opt.step(closure)
    decoder.requires_grad_(False)
    after = errors()
    if not torch.isfinite(after).all() or objective(after)>objective(before)+1.e-10:
        raise ArithmeticError('Decoder objective increased')
    return dict(expert=expert,points=len(z),steps=steps,
                rms0=float(before.square().mean().sqrt()),rms1=float(after.square().mean().sqrt()),
                worst0=float(before.max()),worst1=float(after.max()))


@torch.no_grad()
def adjust(base,x,changed,arm):
    if arm not in ('anchor','patch'):
        raise ValueError(arm)
    net = deepcopy(base).requires_grad_(False)
    obs = x
    if arm=='patch':
        d = net.moe.experts[0].encoder[-1].out_features
        p,_ = probes(x.numpy(),d)
        obs = torch.as_tensor(p,dtype=x.dtype).flatten(0,1)
    m = torch.cat([band(net.moe.gate(encode(net,p))) for p in obs.split(1024)])
    radius = (x-x.mean(0)).square().sum(1).mean().sqrt()
    scores = [repair(net,obs,m[:,i],i,radius) for i in changed]
    allowed = tuple(f'moe.experts.{i}.decoder.' for i in changed)
    for name,v in net.state_dict().items():
        if not name.startswith(allowed) and not torch.equal(v,base.state_dict()[name]):
            raise ValueError('Unpaired parameter update')
    return net,scores


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial,arm):
    args = name,data_seed,seed,mode,trial
    stem = key(*args)
    src = OUT/'spanHead'/stem
    dest = OUT/tag/(stem+'_'+arm)
    dest.mkdir(parents=True,exist_ok=False)
    ds = source(name,data_seed)
    x = ds.high.contiguous()
    records = rows(src/'training.csv')
    changed = [int(r['expert']) for r in records if int(r['rounds'])]
    if not changed or records[0]['observations']!=digest(x):
        raise ValueError('Changed training population or no head changed')
    start = load(src,starting(*args))
    net,training = adjust(start,x.double(),changed,arm)
    w,s,r = fit(net,x.double())
    info = dict(stem=stem,update=arm,name=name,data_seed=data_seed,seed=seed,phase=mode,trial=trial,
                observations=digest(x),weight=digest(w))
    save_state(dest/'inverse.pth',dict(**info,decoders={k:net.moe.experts[k].decoder.state_dict()
                                                      for k in changed}))
    table(dest/'training.csv',[dict(**info,**t) for t in training])
    summary = []
    for grid in (192,384):
        mesh = disk._mesh(name,grid)
        points = torch.from_numpy(mesh[0]@ds.projection_matrix.T)
        batch = measure(net,points,w,s,r,mesh[4])
        summary.extend(dict(**info,n=grid,**row) for row in batch)
        print(stem,grid,[(v['arm'],v['domain'],v['expert'],v['reason']) for v in batch if not v['pl_pass']],flush=True)
    table(dest/'summary.csv',summary)
    if install(net,x.double(),'metric')['weight']!=info['weight']:
        raise ValueError('Wrong cycle metric')
    with torch.enable_grad():
        fold = scan(net,*args,384)
    table(dest/'fold.csv',[{**info,**v} for v in fold])
    lift = torch.from_numpy(ds.projection_matrix.T).double()
    fine = offset(net,512,lift)
    table(dest/'fine.csv',[dict(**info,grid=512,**v) for v in fine])


if __name__=='__main__':
    p = arguments()
    p.add_argument('arm',choices=['anchor','patch'])
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
