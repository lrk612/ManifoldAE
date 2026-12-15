"""Transfer the observation-only coordinate and inverse rule to the dynamical holdout."""
import torch

from echo_edges import build
from echo_gate import fit,penalty
from echo_hold import FRESH
from echo_probe import account,diagnose,heldout
from echo_merge import OUT,arguments,source,starting,key,save_state,digest
from report import rows,table
from span_head import learn
from span_inverse import adjust


NEW = 451195


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial):
    if name!='lorenz':
        raise ValueError('Expected a Lorenz flow')
    args = name,data_seed,seed,mode,trial
    stem = key(*args)
    dest = OUT/tag/stem
    dest.mkdir(parents=True,exist_ok=False)
    ds = source(name,data_seed)
    x = ds.high.contiguous()
    base = starting(*args)
    meta = dict(stem=stem,name=name,data_seed=data_seed,seed=seed,phase=mode,trial=trial,
                observations=digest(x))
    old = rows(OUT/'echoMerge'/stem/'training.csv')
    if {r['observations'] for r in old}!={meta['observations']}:
        raise ValueError('Different training points')
    head,records,_ = learn(base,x,dest)
    table(dest/'training.csv',[dict(**meta,**r) for r in records])
    ids = [r['expert'] for r in records if r['rounds']]
    if not ids:
        raise ValueError('Expected an affected chart')
    new,changes = adjust(head,x.double(),ids,'anchor')
    table(dest/'repair.csv',[dict(**meta,**r) for r in changes])
    save_state(dest/'inverse.pth',dict(**meta,decoders={k:new.moe.experts[k].decoder.state_dict()
                                                       for k in ids}))
    params = [(arm,net,*fit(net,x.double())) for arm,net in
              [('base',base),('head',head),('anchor',new)]]
    output = []
    for split in (FRESH,NEW):
        obs = heldout(ds,split).flatten(0,1).double()
        compare = build(obs,10)
        for arm,net,w,s,r in params:
            p,y,e,_,risk = diagnose(net,obs,w,s,r)
            scores = p-penalty(risk)
            if arm=='base':
                prior,first,err0 = p,scores,e
            elif not torch.equal(prior,p):
                raise ValueError('Original partition changed')
            a,b = account(obs,y,scores,r)
            info = compare(e,first,scores,previous=err0)
            output.append(dict(**meta,test_seed=split,trajectory=digest(obs),weight=digest(w),
                               update=arm,soft=a,hard=b,**info))
            print(stem,split,arm,b,info['after_fail'],info['after_switches'],flush=True)
    table(dest/'summary.csv',output)


if __name__=='__main__':
    torch.set_num_threads(1)
    run(**vars(arguments().parse_args()))
