"""Reassess each distinct trained map. An identical state reuses its paired test."""
import torch

from basin_eval import (arguments,key,model,source,checkpoint,OUT,table,rows,shape,heldout,EVAL,
                        reconstruction,calibrated,sample_rows,audit,partition)
from basin_normal import measure
from echo_head import check,restore


def heads(stem,name,root):
    path = OUT/root/stem
    records = rows(path/'training.csv')
    arms = ('center','ring') if root=='echoHead' else ('dense','buffer')
    base = model(OUT/'basinFit'/stem,name).double()
    fresh = []
    for arm in arms:
        net = restore(path,name,arm)
        ids = [r for r in records if r['arm']==arm]
        delta = check(base,net)
        if (len(ids)!=base.moe.n_experts or any(int(r['changed'])!=delta for r in ids)
                or any(r['gate']!=records[0]['gate'] for r in ids)):
            raise ValueError('Mismatched head weights or training records')
        if delta:
            fresh.append((arm,net))
    return base,fresh


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial,root='echoHead',generate=False,device='cuda'):
    stem = key(name,data_seed,seed,mode,trial)
    base,fresh = heads(stem,name,root)
    if not fresh:
        raise ValueError('Evaluation scheduled for an unchanged network')
    ds = source(name,data_seed)
    dest = OUT/tag/stem
    dest.mkdir(exist_ok=False,parents=True)
    if generate:
        if mode!='diffusion':
            raise ValueError('Only diffusion has a sampler')
        start = model(OUT/'basinFit'/key(name,data_seed,seed,mode,0),name,device,initial=True)
        for arm,net in fresh:
            gen = calibrated(ds,checkpoint(name,data_seed,seed,mode),start,net.float().to(device),
                             data_seed,seed,device,timed=True)
            records = sample_rows(ds,gen,data_seed,seed,arm,device,timed=True)
            table(dest/(arm+'_samples.csv'),[dict(r,name=name) for r in records])
    elif name=='lorenz':
        x = heldout(ds,EVAL).flatten(0,1).double()
        radius = float((ds.high-ds.high.mean(0)).square().sum(1).mean().sqrt())
        for arm,net in fresh:
            table(dest/(arm+'_reconstruction.csv'),reconstruction(net,x,radius))
        audit(dest,seed,[('source',base),*fresh],ds,ds.high,EVAL,partition,baseline='source')
    else:
        from ability_surface import measure as domains
        for arm,net in fresh:
            sub = dest/arm
            sub.mkdir()
            shape(net,name,sub)
            table(sub/'normal.csv',[measure(net,name)])
            coarse,edges = domains(net,name,data_seed)
            table(sub/'coarse.csv',[coarse])
            table(sub/'domains.csv',edges)


if __name__=='__main__':
    p = arguments()
    p.add_argument('--root',default='echoHead',choices=['echoHead','echoDense'])
    p.add_argument('--generate',action='store_true')
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
