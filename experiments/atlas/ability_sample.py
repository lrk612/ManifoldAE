"""Replace only the gate and sample at the original noise draws and clock."""
import argparse
from concurrent.futures import ThreadPoolExecutor

import torch

from ability_fit import ARMS, NAMES, weights
from origin_fit import digest
from origin_report import DRAWS, SEEDS, take
from origin_switch import assemble
from pilot import HERE, OUT, prepare
from core import phase2
from manifolds.evaluate import wasserstein_distance
from manifolds.run import SAMPLES
from report import table
import generate

ROOTS = ('abilityFit','abilityStrict')
SUPPORT = ('support','support_p95','native_support','native_support_p95','off_plane')


def reference(name,seed):
    filename = 'cross_flow_samples.csv' if name=='lorenz' else 'cross_generation.csv'
    rows = [r for r in take(HERE/'results'/filename) if r['arm']=='start'
            and int(r['seed'])==seed and r.get('system','lorenz')==name]
    pairs = {(int(r['draw']),r['mode']):r for r in rows}
    if len(rows)!=len(pairs) or set(pairs)!={(d,m) for d in DRAWS for m in ('soft','hard')}:
        raise ValueError((name,seed,'unpaired starting samples'))
    return pairs


def changed_model(name,seed,root,arm):
    early,late = (('crossFlow/global','crossFlow') if name=='lorenz'
                  else ('originP1','originStrong/original'))
    net = assemble(early,late,name,seed)
    base = weights(root,'start',seed,name)
    # Check the entire clean network, including the original gate, before swapping.
    for old,source in [(net.atlas.autoencoder.backbone,base.autoencoder),(net.atlas.moe,base.moe)]:
        torch.testing.assert_close(old.state_dict(),source.state_dict(),rtol=0,atol=0)
    gate = net.atlas.moe.gate
    trained = weights(root,arm,seed,name).moe.gate.state_dict()
    unchanged = all(torch.equal(v,trained[k]) for k,v in gate.state_dict().items())
    gate.load_state_dict(trained)
    return net,unchanged


def verify_soft(net,x):
    # Check the actual sampling dispatch with and without a nonzero adapter.
    delta = 0.
    for time in (.99,(.99+net.switch_time)/2):
        t = x.new_full((len(x),1),time)
        h = net.atlas.autoencoder.encode(time*x,t)
        f,p = net.atlas.moe.expert_outputs(h)
        y = net.atlas.autoencoder.decode(f.flatten(0,1)).unflatten(0,p.shape)
        soft = (p[:,:,None]*y).sum(1)
        pred,_ = phase2.sampling_prediction(net,time*x,t,net.switch_time)
        torch.testing.assert_close(pred,soft)
        delta = max(delta,float((pred-soft).abs().max()))
    return delta


def evaluate(name,arm,mode,ds,truth,out):
    if name=='lorenz':
        return dict(w1=wasserstein_distance(truth,ds.project_down(out)))
    return generate.score(arm,name,mode,ds,truth,out)


@torch.no_grad()
def run(tag,root,arm,name,seed,device):
    dest = OUT/tag/f'{name}_{seed}_{root}_{arm}_samples.csv'
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    paired = reference(name,seed)
    ds,x,truth,_,_ = prepare(name,1)
    net,reused = changed_model(name,seed,root,arm)
    net.to(device).eval()
    delta = verify_soft(net,x[:256].to(device))
    count = sum(p.numel() for p in net.parameters())
    jobs = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for draw in DRAWS:
            initial = torch.randn((SAMPLES,64),generator=torch.Generator().manual_seed(draw))
            for mode in ('soft','hard'):
                ref = paired[draw,mode]
                meta = dict(name=name,seed=seed,root=root,arm=arm,draw=draw,mode=mode,n=SAMPLES,
                            steps=100,switch=net.switch_time,parameters=count,initial=digest(initial),
                            soft_delta=delta,reused=int(reused),start_w1=ref['w1'])
                for k in ('initial','n','steps','switch','parameters'):
                    if (k!='parameters' or name!='lorenz') and str(meta[k])!=ref[k]:
                        raise ValueError((name,seed,draw,mode,k))
                future = None
                if not reused:
                    out = phase2.sample(net,ds,initial_noise=initial,num_samples=SAMPLES,steps=100,
                                        t_speciation=net.switch_time,hard=mode=='hard')[0]
                    if not torch.isfinite(out).all():
                        raise FloatingPointError((name,seed,arm,draw,mode))
                    future = pool.submit(evaluate,name,arm,mode,ds,truth.numpy(),out.cpu().numpy())
                jobs.append((meta,ref,future))
        rows = []
        for meta,ref,future in jobs:
            result = ref if reused else future.result()
            rows.append({**meta,**{k:result.get(k,'') for k in ('w1',*SUPPORT)}})
        table(dest,rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name',choices=NAMES,required=True)
    p.add_argument('--seed',type=int,choices=SEEDS,required=True)
    p.add_argument('--tag',required=True)
    p.add_argument('--root',choices=ROOTS,required=True)
    p.add_argument('--arm',choices=ARMS,required=True)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
