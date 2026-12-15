"""Klein ablation: same Buffer fit, constrain the observed RMS change of the coordinates."""
from copy import deepcopy

import torch

import disk
from echo_clip import reason
from echo_gate import fit,penalty
from echo_merge import (OUT,Focus,arguments,band,check,digest,key,load,save_state,
                        source,starting,train)
from echo_probe import account,diagnose
from report import rows,table
from verify import encode


@torch.no_grad()
def learn(base,x,folder):
    net = deepcopy(base)
    d = net.moe.experts[0].encoder[-1].out_features
    records = train(net,x.double(),refine=Focus(x,d,.75),rms=True)
    changed = check(base,net)
    # Independently replay the actual candidate-center codes, including bias.
    h = encode(base,x.double())
    support = band(base.moe.gate(h))
    for r in records:
        k = r['expert']
        ids = support[:,k]
        if 'drift' not in r:
            continue
        z = base.moe.experts[k].encoder(h[ids])
        y = net.moe.experts[k].encoder(h[ids])
        scale = (z-z.mean(0)).square().sum(1).mean().sqrt().clamp_min(1.e-8)
        drift = float((y-z).square().sum(1).mean().sqrt()/scale)
        if not (drift<=.01+1.e-10 and abs(drift-r['drift'])<1.e-10):
            raise ArithmeticError('Candidate coordinate budget mismatch')
        r['replayed_drift'] = drift
    save_state(folder/'heads.pth',dict(stem=folder.name,changed=changed,
                                      experts=net.moe.experts.state_dict()))
    restored = load(folder,base)
    torch.testing.assert_close(net.state_dict(),restored.state_dict(),rtol=0,atol=0)
    return restored,records,changed


@torch.no_grad()
def measure(net,x,w,scale,radius,faces):
    """Share expert outputs across policies, then clip each policy independently."""
    scores = {'prior':[], 'metric':[]}
    error,coord,residuals = [],[],[]
    for p in x.split(512):
        prior,y,e,_,risk = diagnose(net,p,w,scale,radius)
        h = encode(net,p)
        coord.append(torch.stack([m.encoder(h) for m in net.moe.experts],1))
        scores['prior'].append(prior)
        scores['metric'].append(prior-penalty(risk))
        # Each batch reports NRMSE. Accumulate squared errors before taking the root.
        error.append([len(p)*u*u for parts in scores.values()
                      for u in account(p,y,parts[-1],radius)])
        residuals.append(e)
    soft_hard = (x.new_tensor(error).sum(0)/len(x)).sqrt().reshape(2,2)
    e = torch.cat(residuals)
    z = torch.cat(coord).numpy()
    result = []
    for (arm,parts),(soft,hard) in zip(scores.items(),soft_hard.tolist()):
        s = torch.cat(parts)
        mask = band(s)
        valid = mask & (e<=.05)
        info = dict(arm=arm,vertices=len(x),soft=soft,hard=hard,
                    covered=int(valid.any(1).sum()),double_ok=int((valid.sum(1)>1).sum()),
                    overlap=int((mask.sum(1)>1).sum()))
        for domain,margin in [('A',0.),('U',.5)]:
            for k in range(s.size(1)):
                row = disk.check(faces,s.numpy(),z[:,k],k,margin)
                if row is None:
                    raise ValueError(f'Empty Klein chart {arm}/{domain}/{k}')
                result.append(dict(**info,domain=domain,**row,reason=reason(row)))
    return result


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial):
    if name!='klein':
        raise ValueError('Expected a Klein surface')
    args = name,data_seed,seed,mode,trial
    stem = key(*args)
    folder = OUT/tag/stem
    ds = source(name,data_seed)
    x = ds.high.contiguous()
    ref, = rows(OUT/'basinFit'/stem/'training.csv')
    if ref['observations']!=digest(x):
        raise ValueError('Changed training observations')
    base = starting(*args)
    folder.mkdir(parents=True,exist_ok=False)
    net,records,changed = learn(base,x,folder)
    meta = dict(name=name,data_seed=data_seed,seed=seed,mode=mode,trial=trial,
                changed=changed,k=net.moe.n_experts,observations=digest(x))
    table(folder/'training.csv',[dict(**meta,**r) for r in records])
    w,scale,radius = fit(net,x.double())
    summary = []
    for n in (192,384):
        mesh = disk._mesh(name,n)
        obs = torch.from_numpy(mesh[0]@ds.projection_matrix.T)
        data = measure(net,obs,w,scale,radius,mesh[4])
        summary.extend(dict(**meta,n=n,weight=digest(w),**r) for r in data)
        print(stem,n,[(r['arm'],r['domain'],r['expert'],r['reason'])
                      for r in data if not r['pl_pass']],flush=True)
    table(folder/'summary.csv',summary)


if __name__=='__main__':
    torch.set_num_threads(1)
    run(**vars(arguments().parse_args()))
