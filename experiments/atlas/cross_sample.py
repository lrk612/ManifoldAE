"""Change only the decoders. Reuse the early denoiser, adapter and sampling clock."""
import argparse
from concurrent.futures import ThreadPoolExecutor

import torch

from cross_derivative import ARMS, EXTRA
from origin_fit import digest
from origin_switch import assemble
from origin_report import DRAWS, take
from pilot import OUT, SHAPES, load, prepare
from core import phase2
from manifolds.run import SAMPLES
from report import table
import generate


def replace_decoders(atlas,trained):
    # The calibrated backbone wraps the original autoencoder in a noise adapter.
    for base,other in [(atlas.autoencoder.backbone,trained.autoencoder),(atlas.moe,trained.moe)]:
        for k,v in base.state_dict().items():
            if 'decoder.' not in k and not torch.equal(v,other.state_dict()[k]):
                raise ValueError(f'Mismatch in fixed network: {k}')
    atlas.autoencoder.backbone.decoder.load_state_dict(trained.autoencoder.decoder.state_dict())
    for left,right in zip(atlas.moe.experts,trained.moe.experts):
        left.decoder.load_state_dict(right.decoder.state_dict())


@torch.no_grad()
def run(tag,source,name,seed,device,*,matched=False):
    if seed not in (11,17,23):
        raise ValueError('No paired sampling on the second projection')
    ds,x,truth,_,_ = prepare(name,1)
    base = 'originStrong'
    reference = take(OUT/base/f's{seed}'/f'{name}.csv',system=name,seed=seed)
    paired = {(int(r['draw']),r['mode']):r for r in reference if r['stage']=='original'}
    dest = OUT/tag/f'{name}_{seed}_sample.csv'
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    jobs = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        arms = tuple(r['arm'] for r in take(OUT/source/f'{name}_{seed}_train.csv',name=name,seed=seed))
        expected = [('v_loss',)] if matched else [ARMS,EXTRA]
        if arms not in expected:
            raise ValueError(arms)
        for arm in arms:
            net = assemble('originP1',source if matched else base+'/original',name,seed)
            if not matched:
                model = load(name,f'{source}/{arm}/s{seed}')
                replace_decoders(net.atlas,model)
            net = net.to(device)
            # Verify actual sampler dispatch, not just the standalone network.
            a = x[:256].to(device)
            t = a.new_full((len(a),1),.99)
            h = net.atlas.autoencoder.encode(.99*a,t)
            f,p = net.atlas.moe.expert_outputs(h)
            y = net.atlas.autoencoder.decode(f.flatten(0,1)).unflatten(0,p.shape)
            soft = (p[:,:,None]*y).sum(1)
            pred,_ = phase2.sampling_prediction(net,.99*a,t,net.switch_time)
            torch.testing.assert_close(pred,soft)
            delta = float((pred-soft).abs().max())
            for draw in DRAWS:
                initial = torch.randn((SAMPLES,64),generator=torch.Generator().manual_seed(draw))
                for route in ('soft','hard'):
                    ref = paired[draw,route]
                    meta = dict(arm=arm,seed=seed,draw=draw,initial=digest(initial),soft_delta=delta,
                                n=SAMPLES,steps=100,switch=net.switch_time,parameters=sum(p.numel() for p in net.parameters()))
                    for k in ('initial','n','steps','switch','parameters'):
                        if str(meta[k])!=ref[k]:
                            raise ValueError((name,seed,route,k))
                    out = phase2.sample(net,ds,initial_noise=initial,num_samples=SAMPLES,steps=100,
                                        t_speciation=net.switch_time,hard=route=='hard')[0]
                    if not torch.isfinite(out).all():
                        raise FloatingPointError((arm,seed,draw,route))
                    future = pool.submit(generate.score,arm,name,route,ds,truth.numpy(),out.cpu().numpy())
                    jobs.append((meta,future))
            net.cpu()
        table(dest,[dict(meta,**future.result()) for meta,future in jobs])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('source')
    p.add_argument('name',choices=SHAPES)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--device',default='cuda')
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.tag,args.source,args.name,args.seed,args.device)
