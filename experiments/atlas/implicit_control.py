"""Pair ordinary Soft with supported Soft on exactly the same guarded inverse."""
import torch

from pilot import OUT
from compact_test import paired
from coverage_probe import checkpoint
from implicit_guard import guarded
from implicit_mix import Supported
from inverse_audit import arguments
from overlap_inverse import Clean
from overlap_residual import points
from pair_eval import groups,samples
from report import table
from step_eval import explicit
from step_probe import probe
from tangent_direct import data


@torch.no_grad()
def run(cfg):
    state = checkpoint(OUT/cfg.tag/'model.pth')
    cfg.name = state['name']
    early,p = data(cfg)
    dest = OUT/cfg.dest
    dest.mkdir(exist_ok=False,parents=True)
    net = guarded(early,state,OUT/cfg.saved/'0.35',p,cfg.device)
    seq,factor = groups(cfg,p)
    x = seq['test'].to(p.a)
    small = x[torch.linspace(0,len(x)-1,512,device=x.device).long()]
    controls = [('raw',net.moe),('frozen',Supported(net.moe).eval())]
    rows = []
    for mode,moe in controls:
        net.moe = moe
        _,v = paired(net,net,small,factor)
        noisy = explicit(net,x[:64],.8)
        err,hard = [],[]
        checks = []
        for u in x.split(512):
            t = u.new_full((len(u),1),.99)
            h = net.autoencoder.encode(.99*u,t)
            f,w = moe.expert_outputs(h)
            y = net.autoencoder.decode(f.flatten(0,1)).unflatten(0,w.shape)
            mix = (y*w[:,:,None]).sum(1)
            if not err:
                actual = net(.99*u,t)[0]
                checks.append(float((actual-mix).abs().max()))
                torch.testing.assert_close(actual,mix,atol=5.e-5,rtol=5.e-5)
            top = moe.gate(h).argmax(1)
            if not (top==w.argmax(1)).all():
                raise ValueError('Changed hard route.')
            hard.append(y[torch.arange(len(u),device=u.device),top]-u)
            err.append(mix-u)
        def rms(errors):
            return float(torch.cat(errors).double().square().mean().sqrt()*factor)
        stats = samples(net,cfg,p,x,factor)
        row = dict(name=cfg.name,seed=state['seed'],mode=mode,v_after=v,
                   hard=rms(hard),soft=rms(err),soft_check=max(checks),noisy_check=noisy,**stats)
        print('generation',row,flush=True)
        rows.append(row)
    table(dest/'control.csv',rows)
    # The last model changes only the weights. The ordinary Soft reference at
    # the same points is stored by implicit_guard.py at scale 1.
    net.autoencoder.enc = Clean()
    test,b = [u.to(cfg.device) for u in points(p,cfg.name,128)]
    row = probe(net,test,b)
    print('frozen',row['soft_bad'],row['soft_max'],row['domain_max'],flush=True)
    table(dest/'frozen.csv',[row])


if __name__=='__main__':
    run(arguments().parse_args())
