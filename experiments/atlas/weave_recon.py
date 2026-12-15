"""Paired clean endpoints on the v7 evaluation sets, separate from the PL audit."""
import torch

from echo_probe import account,diagnose
from flow_test import heldout
from island_draw import TEST
from island_surface_draw import points
from report import HERE,rows,table
from slope_fit import OUT,arguments,digest,key
from weave_fit import prepare,scores


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial):
    args = name,data_seed,seed,mode,trial
    stem = key(*args)
    path = OUT/tag/stem
    if path.exists():
        raise FileExistsError(path)
    ds,net,w,scale,radius,params = prepare(args)
    if name=='lorenz':
        x = heldout(ds,TEST).flatten(0,1).double()
        baseline = float((ds.high-ds.high.mean(0)).square().sum(1).mean().sqrt())
    else:
        x = points(name,'scan',256**2 if name=='circle' else 256)
        baseline = float((x-x.mean(0)).square().sum(1).mean().sqrt())
    old, = [r for r in rows(HERE/'results/echo_merge_reconstruction.csv')
            if r['stem']==stem and r['policy']=='timed']
    if old['observations']!=digest(x) or int(old['n'])!=len(x):
        raise ValueError('Different evaluation set')
    prior,y,_,_,risk = diagnose(net,x,w,scale,radius)
    meta = dict(name=name,stem=stem,data_seed=data_seed,seed=seed,phase=mode,trial=trial,
                weight=digest(w),observations=digest(ds.high),states=digest(x),
                test_seed=old['test_seed'],cohort=old['cohort'],n=len(x),radius=baseline)
    records = []
    for policy,theta in params.items():
        soft,hard = account(x,y,scores(prior,risk,theta),baseline)
        if not int(old['changed']) and policy=='metric':
            for field,value in [('soft',soft),('hard',hard)]:
                if abs(float(old[field])-value)>1.e-9:
                    raise ArithmeticError((stem,field,value,old[field]))
        records.append(dict(**meta,policy=policy,soft=soft,hard=hard))
    path.mkdir(parents=True,exist_ok=False)
    table(path/'reconstruction.csv',records)


if __name__=='__main__':
    torch.set_num_threads(1)
    run(**vars(arguments().parse_args()))
