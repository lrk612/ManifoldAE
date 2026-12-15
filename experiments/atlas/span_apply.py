"""Independent sampling and dense switching tests after a transferable inverse update."""
import torch

from echo_merge import OUT,arguments,source,starting,key,digest,load,draw
from report import rows,table
from span_flow import Tracks,audit,lineage,fit,FRESH


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial,device='cuda'):
    if mode!='diffusion' or name!='lorenz':
        raise ValueError('Expected Lorenz diffusion network')
    args = name,data_seed,seed,mode,trial
    stem = key(*args)
    source_dir = OUT/'spanTransfer'/stem
    net = load(source_dir,starting(*args))
    state = torch.load(source_dir/'inverse.pth',map_location='cpu',weights_only=True)
    ds = source(name,data_seed)
    x = ds.high.contiguous()
    if state['stem']!=stem or state['observations']!=digest(x):
        raise ValueError('Wrong training points')
    for k,sd in state['decoders'].items():
        net.moe.experts[k].decoder.load_state_dict(sd)
    w,scale,r = fit(net,x.double())
    parents = lineage(net.moe.gate,net.moe.n_experts)
    a, = [t for t in rows(source_dir/'summary.csv') if t['test_seed']==str(FRESH)
          and t['update']=='anchor']
    if digest(w)!=a['weight']:
        raise ValueError('Wrong adapter input')
    dest = OUT/tag/stem
    dest.mkdir(parents=True,exist_ok=False)
    # As in spanFlow, also test the unpenalised partition. Its decoder has changed.
    from echo_probe import diagnose,heldout
    from echo_edges import build
    from echo_gate import penalty
    obs = heldout(ds,FRESH).double()
    obs = obs.flatten(0,1)
    prior,_,err,_,risk = diagnose(net,obs,w,scale,r)
    info = build(obs,10)(err,prior,prior-penalty(risk))
    ref = {**a,'observations':a['trajectory'],**info}
    table(dest/'control.csv',[ref])
    scores,events = audit(net,Tracks(ds,FRESH),parents,w,scale,r,ref)
    header = dict(name=name,data_seed=data_seed,seed=seed,phase=mode,trial=trial,test_seed=FRESH,
                  stem=stem,weight=a['weight'],observations=a['trajectory'])
    table(dest/'ties.csv',[dict(**header,**v) for v in events])
    meta = dict(radius=float(r),k=len(parents),parents=' '.join(map(str,parents.tolist())))
    table(dest/'summary.csv',[dict(**header,**meta,**s) for s in scores])
    draw(dest,ds,net,*args,'anchor',device)


if __name__=='__main__':
    p = arguments()
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
