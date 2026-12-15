"""Decoder-only ablation on exactly the charts selected for coordinate training."""
import torch

from echo_gate import fit,penalty
from echo_hold import FRESH
from echo_merge import OUT,arguments,source,starting,key,digest,save_state
from echo_probe import diagnose,account,heldout
from report import rows,table
from span_flow import inspect,lineage
from span_head import disk,measure
from span_inverse import adjust
from span_transfer import NEW


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial):
    args = name,data_seed,seed,mode,trial
    stem = key(*args)
    ds = source(name,data_seed)
    x = ds.high.contiguous().double()
    if name=='klein':
        src = OUT/'spanHead'/stem
        path = OUT/'spanInverse'/(stem+'_anchor')/'training.csv'
    elif name=='lorenz':
        src = OUT/'spanTransfer'/stem
        path = src/'repair.csv'
    else:
        raise ValueError(name)
    ref = rows(src/'training.csv')
    if {r['observations'] for r in ref}!={digest(ds.high.contiguous())}:
        raise ValueError('Training population changed')
    ids = [int(r['expert']) for r in ref if int(r['rounds'])]
    base = starting(*args)
    net,log = adjust(base,x,ids,'anchor')
    if [(r['expert'],r['points']) for r in log]!=[(int(r['expert']),int(r['points'])) for r in rows(path)]:
        raise ValueError('Decoder support changed')
    w,s,r = fit(net,x)
    info = dict(stem=stem,name=name,data_seed=data_seed,seed=seed,phase=mode,trial=trial,
                update='decoder',observations=digest(ds.high.contiguous()),weight=digest(w))
    dest = OUT/tag/stem
    dest.mkdir(parents=True,exist_ok=False)
    save_state(dest/'inverse.pth',dict(**info,decoders={k:net.moe.experts[k].decoder.state_dict() for k in ids}))
    table(dest/'training.csv',[dict(**info,**t) for t in log])
    results = []
    if name=='klein':
        mesh = disk._mesh(name,384)
        obs = torch.from_numpy(mesh[0]@ds.projection_matrix.T)
        batch = measure(net,obs,w,s,r,mesh[4])
        results = [dict(**info,n=384,**v) for v in batch]
    else:
        parents = lineage(net.moe.gate,net.moe.n_experts)
        for split in (FRESH,NEW):
            test = heldout(ds,split).double()
            obs = test.flatten(0,1)
            p,y,e,_,risk = diagnose(net,obs,w,s,r)
            z = p-penalty(risk)
            a,b = account(obs,y,z,r)
            counts,_,_ = inspect(z.view(*test.shape[:2],-1),e.view(*test.shape[:2],-1),parents)
            results.append(dict(**info,test_seed=split,trajectory=digest(obs),soft=a,hard=b,**counts))
    table(dest/'summary.csv',results)


if __name__=='__main__':
    torch.set_num_threads(1)
    run(**vars(arguments().parse_args()))
