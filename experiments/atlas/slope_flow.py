"""Hold the trajectory fixed and let the learned gate relocate every physical switch."""
import math
import torch

from echo_gate import fit
from echo_hold import FRESH
from echo_probe import account,diagnose,penalty
from span_flow import lineage
from slope_dense import cached,evaluate
from slope_run import comparison
from slope_fit import OUT,arguments,digest,key,restore,source
from report import rows,table


ARMS = ('base','head','decoder','anchor','local','retain','guard')
NEW = 451196
FIELDS = ('tie_gap','tie_side','velocity_gap','velocity_error')


def match(folder,summary):
    ref = rows(folder/'summary.csv')
    for v in summary:
        old, = [r for r in ref if r['arm']=='metric' and int(r['grid'])==v['grid']]
        for k in ('states','n','covered','overlap','double_ok','switches','fail','inside',
                  'child_switches','valid','interrupted','tie_fail'):
            if str(v[k])!=old[k]:
                raise ValueError((folder,k,v[k],old[k]))
        for field in FIELDS:
            for suffix in ('_p95','_max'):
                k = field+suffix
                if not math.isclose(float(v[k]),float(old[k]),abs_tol=1.e-7,rel_tol=1.e-7):
                    raise ValueError((folder,k,v[k],old[k]))


def cases(summary,events):
    for v in summary:
        for field in FIELDS:
            i = v[field+'_id']
            r = events[i]
            if r['id']!=i or r['third']!=-1 or r[field]!=v[field+'_max']:
                raise ValueError('Invalid visible root')
            yield dict(**r,grid=v['grid'],criterion=field)


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial,device='cuda'):
    args = name,data_seed,seed,mode,trial
    stem = key(*args)
    folder = OUT/tag/stem
    folder.mkdir(parents=True,exist_ok=False)
    ds = source(name,data_seed)
    blocks,examples = [],[]
    for arm in (comparison(data_seed) if tag=='slopeJFlow' else ARMS):
        net = restore(args,arm)
        w,scale,r = fit(net,ds.high.contiguous().double())
        k = net.moe.n_experts
        parents = lineage(net.moe.gate,k)
        for split in (FRESH,NEW):
            summary,events = evaluate(net,ds,w,scale,r,split,device)
            if split==FRESH and mode=='diffusion' and arm in ('base','anchor'):
                match(OUT/('spanFlow' if arm=='base' else 'spanApply')/stem,summary)
            seq = cached(ds,split)[0].original.flatten(0,1)
            p,y,err,_,risk = diagnose(net,seq,w,scale,r)
            s = p-penalty(risk)
            soft,hard = account(seq,y,s,r)
            meta = dict(name=name,stem=stem,data_seed=data_seed,seed=seed,phase=mode,trial=trial,
                        update=arm,test_seed=split,weight=digest(w),trajectory=digest(seq),k=k,
                        parents=' '.join(map(str,parents.tolist())))
            for v in summary:
                # Reconstruction uses the 2,000 native observations, not repeated dense frames.
                blocks.append(dict(**meta,**v,soft=soft if v['grid']==1 else None,
                                   hard=hard if v['grid']==1 else None))
            examples.extend(dict(**meta,**v) for v in cases(summary,events))
            print(stem,arm,split,hard,summary[-1]['tie_fail'],summary[-1]['velocity_gap_p95'],flush=True)
    table(folder/'summary.csv',blocks)
    table(folder/'cases.csv',examples)


if __name__=='__main__':
    p = arguments()
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
