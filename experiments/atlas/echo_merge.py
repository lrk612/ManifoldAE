"""Apply one observation-only orientation rule before refitting the cycle metric."""
from copy import deepcopy
import torch

from basin_eval import arguments,key,model,shape,reconstruction,partition,replay,audit
from basin_replay import TEST as OLD
from echo_dense import Focus
from echo_eval import install
from echo_head import check,restore
from echo_probe import TEST,OUT,heldout,source,network,digest,table
from echo_rank import train
from echo_time import draw
from pilot import save_state
from sector_split_eval import band


def starting(name,data_seed,seed,mode,trial):
    if name=='lorenz':
        net,t = network(name,data_seed,seed,mode,'refined')
        if t!=trial:
            raise ValueError('Wrong initial partition')
        return net
    return model(OUT/'basinFit'/key(name,data_seed,seed,mode,trial),name).double()


def load(path,base):
    state = torch.load(path/'heads.pth',map_location='cpu',weights_only=True)
    if state['stem']!=path.name:
        raise ValueError('Mismatched coordinate heads')
    net = deepcopy(base)
    net.moe.experts.load_state_dict(state['experts'])
    if check(base,net)!=state['changed']:
        raise ValueError('Changed layers')
    return net


def learn(base,x,folder):
    net = deepcopy(base)
    d = net.moe.experts[0].encoder[-1].out_features
    # Same 0.75 training buffer and 0.5 test domain at every training seed.
    records = train(net,x.double(),refine=Focus(x,d,.75))
    changed = check(base,net)
    save_state(folder/'heads.pth',dict(stem=folder.name,changed=changed,
                                      experts=net.moe.experts.state_dict()))
    restored = load(folder,base)
    torch.testing.assert_close(restored.state_dict(),net.state_dict(),rtol=0,atol=0)
    return restored,records,changed


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial,generate=False,device='cuda'):
    stem = key(name,data_seed,seed,mode,trial)
    folder = OUT/tag/stem
    folder.mkdir(parents=True,exist_ok=False)
    ds = source(name,data_seed)
    base = starting(name,data_seed,seed,mode,trial)
    if generate:
        if mode!='diffusion':
            raise ValueError('No sampler in the clean control')
        net = load(OUT/'echoMerge'/stem,base)
        draw(folder,ds,net,name,data_seed,seed,mode,trial,'buffer',device)
        return
    x = ds.high.contiguous()
    net,records,changed = learn(base,x,folder)
    if name!='lorenz':
        # This check runs after fitting. The archived ablation never selects the update.
        old = OUT/'echoDense'/stem
        other = restore(old,name,'buffer') if old.is_dir() else base
        torch.testing.assert_close(net.state_dict(),other.state_dict(),rtol=0,atol=0)
    header = dict(name=name,data_seed=data_seed,seed=seed,mode=mode,trial=trial,
                  changed=changed,k=net.moe.n_experts,observations=digest(x))
    table(folder/'training.csv',[dict(**header,**v) for v in records])
    if not changed:
        return
    if name=='lorenz':
        from echo_hold import FRESH
        from echo_edges import build
        from echo_probe import diagnose,account
        from echo_gate import fit,penalty
        # Each model uses its own predictions on exactly the same intervals.
        updates = []
        w,s,r = fit(net,x.double())
        w0,s0,r0 = fit(base,x.double())
        for split in (TEST,FRESH):
            obs = heldout(ds,split).flatten(0,1).double()
            prior,y,e,_,a = diagnose(net,obs,w,s,r)
            old,yo,eo,_,b = diagnose(base,obs,w0,s0,r0)
            if not torch.equal(prior,old):
                raise ValueError('Base partition changed')
            score = prior-penalty(a)
            other = prior-penalty(b)
            compare = build(obs,10)
            u,v = account(obs,y,score,r)
            updates.append(dict(test_seed=split,observations=digest(obs),soft=u,hard=v,
                                candidate_xor=int((band(score)!=band(other)).sum()),
                                **compare(e,other,score,previous=eo)))
        table(folder/'paired.csv',updates)
    info = install(net,x.double(),'metric')
    table(folder/'branch.csv',[dict(**header,**info)])
    if name=='lorenz':
        obs = heldout(ds,TEST).flatten(0,1).double()
        radius = float((x-x.mean(0)).square().sum(1).mean().sqrt())
        table(folder/'reconstruction.csv',reconstruction(net,obs,radius))
        table(folder/'replay.csv',replay(net,ds,heldout(ds,OLD),data_seed,seed,mode,'merged'))
        audit(folder,seed,[('merged',net)],ds,x,TEST,partition,baseline='merged')
    else:
        from ability_surface import measure
        from basin_fold import scan
        from island_surface_draw import points
        from verify import encode
        install(base,x.double(),'metric')
        samples = points(name,'scan',256**2 if name=='circle' else 256)
        a = base.moe.gate(encode(base,samples))
        b = net.moe.gate(encode(net,samples))
        table(folder/'paired.csv',[dict(n=len(a),observations=digest(samples),
              changed=int((a.argmax(1)!=b.argmax(1)).sum()),candidate_xor=int((band(a)!=band(b)).sum()))])
        shape(net,name,folder)
        coarse,domains = measure(net,name,data_seed)
        table(folder/'coarse.csv',[coarse])
        table(folder/'domains.csv',domains)
        if name in ('torus','klein','mobius'):
            with torch.enable_grad():
                table(folder/'fold.csv',scan(net,name,data_seed,seed,mode,trial,192))
        if name=='klein':
            from echo_stress import measure as scan_grid
            lift = torch.from_numpy(ds.projection_matrix.T).double().to(device)
            fine = scan_grid(net.to(device),512,lift)
            table(folder/'fine.csv',[dict(v,grid=512) for v in fine])


if __name__=='__main__':
    p = arguments()
    p.add_argument('--generate',action='store_true')
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
