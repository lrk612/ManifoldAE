"""Differential and inverse tests for each policy on its own analytic domains."""
import torch

from ability_surface import measure
from report import table
from slope_fit import OUT,arguments,digest,key
from weave_fit import Gate,prepare


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial):
    args = name,data_seed,seed,mode,trial
    dest = OUT/tag/key(*args)
    if dest.exists() or name=='lorenz':
        raise ValueError(dest)
    ds,net,w,scale,_,params = prepare(args)
    prior = net.moe.gate
    meta = dict(name=name,data_seed=data_seed,seed=seed,phase=mode,trial=trial,stem=key(*args),
                weight=digest(w),observations=digest(ds.high))
    summary,details = [],[]
    for policy,theta in params.items():
        try:
            net.moe.gate = Gate(net,w,scale,theta)
            stats,domains = measure(net,name,data_seed)
        finally:
            net.moe.gate = prior
        # The legacy geometric audit also returns raw softmax scores. Only
        # weave_study accounts for the endpoint weights used in the sampler.
        record = {k:v for k,v in stats.items() if not k.startswith(('soft','seam_soft'))}
        info = dict(**meta,policy=policy)
        summary.append({**record,**info})
        details.extend(dict(**info,**r) for r in domains)
        print(policy,stats['U_pl_pass'],stats['seam_edges'],stats.get('outside'),flush=True)
    dest.mkdir(parents=True,exist_ok=False)
    table(dest/'geometry.csv',summary)
    table(dest/'domains.csv',details)


if __name__=='__main__':
    torch.set_num_threads(1)
    run(**vars(arguments().parse_args()))
