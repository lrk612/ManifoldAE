"""Direct checks of the trained risk gate on the unmodified inference path."""
from copy import deepcopy

import torch

from basin_eval import shape,reconstruction,partition,replay,audit,checkpoint,model,key
from basin_replay import TEST as OLD
from chord_draw import calibrated,sample_rows,timed_weights
from echo_gate import Echo,fit
from echo_probe import (TEST,OUT,heldout,source,network,digest,table,slug,arguments)
from verify import encode


def install(net,x,arm):
    w,scale,r = fit(net,x)
    if arm not in ('cycle','metric'):
        raise ValueError('Only feature-based gates can be installed')
    net.moe.gate = Echo(net,w,scale,arm)
    return dict(weight=digest(w),scale=float(scale),radius=float(r),
                learned=w.numel() if arm=='metric' else 0)


def verify(net,x,individual=False):
    # Rebuild directly using the sampler's experts, avoiding the gate's own helpers.
    chart = net.atlas
    gate = chart.moe.gate
    base = chart.autoencoder.backbone
    if gate.base is not base or gate.branches is not chart.moe.experts:
        raise ValueError('Gate lost the frozen backbone or expert weights')
    stats = {}
    for label,time in [('end',.99),('mid',(.99+net.switch_time)/2)]:
        t = x.new_full((len(x),1),time)
        h = chart.autoencoder.encode(time*x,t)
        f = torch.stack([expert(h)[0] for expert in chart.moe.experts],1)
        if individual:
            # A separate double-precision check changes the matrix multiplication batch size.
            y = torch.stack([base.decode(z) for z in f.unbind(1)],1)
            h2 = torch.stack([encode(chart,u) for u in y.unbind(1)],1)
        else:
            # Match the sampler's float32 batch layout, retaining independent expert outputs.
            y = base.decode(f.flatten(0,1)).unflatten(0,f.shape[:2])
            h2 = base.encode(.99*y.flatten(0,1),x.new_full((len(x)*y.size(1),1),.99)).view_as(f)
        dh = h2-h[:,None]
        diff = dh@gate.weight if gate.arm=='metric' else dh/gate.scale
        expected = gate.prior(h)-((diff.norm(dim=2)-.025).clamp_min(0.)/.0125).square()
        logits = gate(h)
        tol = 1.e-9 if individual else 0.
        torch.testing.assert_close(logits,expected,rtol=tol,atol=tol)
        v = timed_weights(expected,t)
        soft,w = net(time*x,t)
        hard,_ = net(time*x,t,hard=True)
        torch.testing.assert_close(w.squeeze(-1),v,rtol=tol,atol=tol)
        torch.testing.assert_close(soft,(v[:,:,None]*y).sum(1),rtol=tol,atol=tol)
        torch.testing.assert_close(hard,y[torch.arange(len(y)),expected.argmax(1)])
        stats[label+'_delta'] = float((w.squeeze(-1)-v).abs().max())
        stats[label+'_changed'] = int((gate.prior(h).argmax(1)!=expected.argmax(1)).sum())
    return stats


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,base,arm='metric',device='cuda',generate=False):
    folder = OUT/tag/slug(name,data_seed,seed,mode,base)
    folder.mkdir(parents=True,exist_ok=False)
    ds = source(name,data_seed)
    net,trial = network(name,data_seed,seed,mode,base)
    x = ds.high.contiguous().double()
    meta = install(net,x,arm)
    meta.update(arm=arm,name=name,data_seed=data_seed,seed=seed,mode=mode,trial=trial,base=base,
                observations=digest(ds.high),k=net.moe.n_experts,
                parameters=sum(p.numel() for p in net.parameters()))
    if generate:
        if mode!='diffusion':
            raise ValueError('Missing diffusion model')
        if base=='island':
            from chord_base import initial
            start = initial('chordFit',data_seed,seed,mode,device)
        else:
            start = model(OUT/'basinFit'/key(name,data_seed,seed,mode,0),name,device,initial=True)
        gen = calibrated(ds,checkpoint(name,data_seed,seed,mode),start,net.float().to(device),
                         data_seed,seed,device,timed=True)
        meta.update(verify(gen,ds.high[:256].to(device)))
        checks = verify(deepcopy(gen).cpu().double(),ds.high[:256].double(),individual=True)
        meta.update({'individual_'+k:v for k,v in checks.items()})
        samples = sample_rows(ds,gen,data_seed,seed,arm,device,timed=True)
        table(folder/'samples.csv',[dict(r,name=name) for r in samples])
    elif name=='lorenz':
        obs = heldout(ds,TEST).flatten(0,1).double()
        radius = float((ds.high-ds.high.mean(0)).square().sum(1).mean().sqrt())
        table(folder/'reconstruction.csv',reconstruction(net,obs,radius))
        table(folder/'replay.csv',replay(net,ds,heldout(ds,OLD),data_seed,seed,mode,arm))
        # Same charts, new gate: rerun the search on its own domains.
        audit(folder,seed,[(arm,net)],ds,ds.high,TEST,partition,baseline=arm)
    else:
        from ability_surface import measure
        shape(net,name,folder)
        coarse,domains = measure(net,name,data_seed)
        table(folder/'coarse.csv',[coarse])
        table(folder/'domains.csv',domains)
        if name in ('klein','torus','mobius'):
            from basin_fold import scan
            with torch.enable_grad():
                fold = scan(net,name,data_seed,seed,mode,trial,192)
            table(folder/'fold.csv',fold)
    table(folder/'branch.csv',[meta])


if __name__=='__main__':
    p = arguments()
    p.add_argument('--arm',default='metric',choices=('metric','cycle'))
    p.add_argument('--device',default='cuda')
    p.add_argument('--generate',action='store_true')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
