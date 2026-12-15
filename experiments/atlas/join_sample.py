"""Sample after expert training with a fixed or independently refitted noise adapter."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import torch

from ability_fit import NAMES
from ability_sample import SUPPORT, changed_model, evaluate, verify_soft
from origin_fit import digest
from origin_report import DRAWS, SEEDS, take
from pilot import HERE, OUT, prepare, save_state
from core import phase2
from manifolds.run import SAMPLES
from report import table
import noise


def reference(name,seed):
    rows = [r for r in take(HERE/'results'/'ability_samples.csv') if r['name']==name
            and int(r['seed'])==seed and r['root']=='abilityFit' and r['arm']=='set']
    pairs = {(int(r['draw']),r['mode']):r for r in rows}
    if len(rows)!=len(pairs) or set(pairs)!={(d,m) for d in DRAWS for m in ('soft','hard')}:
        raise ValueError((name,seed,'missing or duplicated set-gate samples'))
    return pairs


def install(net,clean):
    # Copy only the trainable blocks. The full comparison also checks time embeddings.
    late = net.atlas
    late.autoencoder.backbone.decoder.load_state_dict(clean.autoencoder.decoder.state_dict())
    late.moe.experts.load_state_dict(clean.moe.experts.state_dict())
    for actual,expected in [(late.autoencoder.backbone,clean.autoencoder),(late.moe,clean.moe)]:
        torch.testing.assert_close(actual.state_dict(),expected.state_dict(),rtol=0,atol=0)


def verify_hard(net,x):
    delta = 0.
    for time in (.99,(.99+net.switch_time)/2):
        t = x.new_full((len(x),1),time)
        h = net.atlas.autoencoder.encode(time*x,t)
        f,p = net.atlas.moe.expert_outputs(h)
        owner = p.argmax(1)
        selected = net.atlas.autoencoder.decode(f[torch.arange(len(x),device=x.device),owner])
        pred,g = phase2.sampling_prediction(net,time*x,t,net.switch_time,hard=True)
        if not torch.equal(g,torch.nn.functional.one_hot(owner,p.size(1)).to(g)):
            raise ValueError('Unexpected Hard routing')
        torch.testing.assert_close(pred,selected)
        delta = max(delta,float((pred-selected).abs().max()))
    return delta


def refit(net,clean,x,seed,*,routing=None):
    # Fresh initialization and the same loss, batch size and updates as noise.run.
    torch.manual_seed(seed)
    adapter = noise.NoiseEncoder(x.size(1)).to(x.device)
    cfg = SimpleNamespace(batch=256,steps=5000,sample_target=False)
    if routing is None:
        noise.fit(clean,adapter,x,net.switch_time,cfg)
    else:
        noise.fit(clean,adapter,x,net.switch_time,cfg,routing=routing)
    net.atlas.autoencoder.adapter.load_state_dict(adapter.state_dict())


@torch.no_grad()
def check_endpoint(net,clean,x):
    # The correction must vanish at .99, including for the recalibrated model.
    for pts in x.split(256):
        t = pts.new_full((len(pts),1),.99)
        h = clean.autoencoder.encode(.99*pts,t)
        if not torch.equal(h,net.atlas.autoencoder.encode(.99*pts,t)):
            raise ValueError('Adapter changed clean coordinates')


@torch.no_grad()
def run(tag,source,name,seed,arm,device,recalibrate=False,split=False):
    from join_train import network
    folder = OUT/tag
    folder.mkdir(parents=True,exist_ok=True)
    dest = folder/f'{name}_{seed}_{arm}_samples.csv'
    state = folder/f'{name}_{seed}_{arm}_adapter.pth'
    for path in (dest,state):
        if path.exists():
            raise FileExistsError(path)
    paired = reference(name,seed)
    ds,x,truth,*_ = prepare(name,1)
    net,_ = changed_model(name,seed,'abilityFit','set')
    extra = 0
    if split:
        from copy import deepcopy
        from sector_split import load_model
        if name!='lorenz':
            raise ValueError('Unexpected split system')
        clean = load_model(source,seed,arm)
        extra = (sum(p.numel() for p in clean.moe.parameters())
                 -sum(p.numel() for p in net.atlas.moe.parameters()))
        net.atlas.moe = deepcopy(clean.moe)
    else:
        clean = network(source,name,seed,arm,device='cpu').eval().requires_grad_(False)
    install(net,clean)
    count = sum(p.numel() for p in net.parameters())
    draws = {}
    for draw in DRAWS:
        draws[draw] = torch.randn((SAMPLES,64),generator=torch.Generator().manual_seed(draw))
        for mode in ('soft','hard'):
            ref = paired[draw,mode]
            if (ref['initial']!=digest(draws[draw]) or int(ref['n'])!=SAMPLES or int(ref['steps'])!=100
                or float(ref['switch'])!=net.switch_time or int(ref['parameters'])+extra!=count):
                raise ValueError((name,seed,arm,draw,mode,'generation protocol mismatch'))

    net.to(device).eval().requires_grad_(False)
    clean.to(device)
    x = x.to(device)
    if recalibrate:
        with torch.enable_grad():
            refit(net,clean,x,seed)
    check_endpoint(net,clean,x)
    soft,hard = verify_soft(net,x[:256]),verify_hard(net,x[:256])
    if recalibrate:
        save_state(state,dict(name=name,source=source,seed=seed,arm=arm,ts=net.switch_time,
                              steps=5000,batch=256,adapter=net.atlas.autoencoder.adapter.state_dict()))

    jobs = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for draw,initial in draws.items():
            for mode in ('soft','hard'):
                out = phase2.sample(net,ds,initial_noise=initial,num_samples=SAMPLES,steps=100,
                                    t_speciation=net.switch_time,hard=mode=='hard')[0]
                if not torch.isfinite(out).all():
                    raise FloatingPointError((name,seed,arm,draw,mode))
                ref = paired[draw,mode]
                meta = dict(name=name,seed=seed,arm=arm,draw=draw,mode=mode,initial=ref['initial'],
                            n=SAMPLES,steps=100,switch=net.switch_time,parameters=count,
                            recalibrated=int(recalibrate),soft_delta=soft,hard_delta=hard,start_w1=ref['w1'])
                future = pool.submit(evaluate,name,arm,mode,ds,truth.numpy(),out.cpu().numpy())
                jobs.append((meta,future))
        rows = []
        for meta,future in jobs:
            result = future.result()
            rows.append({**meta,**{k:result.get(k,'') for k in ('w1',*SUPPORT)}})
        table(dest,rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('source')
    p.add_argument('name',choices=NAMES)
    p.add_argument('--seed',type=int,choices=SEEDS,required=True)
    p.add_argument('--arm',required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--recalibrate',action='store_true')
    p.add_argument('--split',action='store_true')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
