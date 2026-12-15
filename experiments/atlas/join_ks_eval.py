"""Native KS generation, reconstruction and fixed-switch trajectory diagnostics."""
import argparse
import copy
import math
from pathlib import Path

import torch

from chart_boundary import probe
from cross_flow_eval import trajectory
from join_flow import summarize
from origin_fit import digest
from origin_report import DRAWS
from pilot import OUT
from core.phase2 import sampling_prediction
from pde.evaluate import SAMPLES, generation_distance, reconstruct, sample
from pde_transfer import even
from report import table


def fields(dataset,center,scale):
    # Follow pde.evaluate exactly, including the device used to choose each subset.
    test = dataset['test'].flatten(0,1).to(center.device)
    if test.shape!=(1313,64) or dataset['test'].size(0)!=1:
        raise ValueError('Expected a single 1,313-frame KS test trajectory')
    train = even(dataset['train'].flatten(0,1),2048).to(center.device)
    reference = (train-train.mean(0)).square().mean().sqrt()
    factor = scale.item()/reference.item()
    if not math.isfinite(factor) or factor<=0:
        raise ValueError('Invalid KS normalization')
    sequence = (test-center)/scale
    subset = even(sequence,1000)
    return sequence,subset,even(subset,SAMPLES),factor


def verify(model,clean,x,clock):
    """Check both dispatches, with and without the time-dependent correction."""
    late = getattr(model,'atlas',model)
    delta = dict(soft_delta=0.,hard_delta=0.)
    for time in (.99,(.99+clock)/2):
        t = x.new_full((len(x),1),time)
        h = late.autoencoder.encode(t*x,t)
        if time==.99:
            torch.testing.assert_close(h,clean.autoencoder.encode(t*x,t),rtol=0,atol=0)
        f,p = late.moe.expert_outputs(h)
        y = late.autoencoder.decode(f.flatten(0,1)).unflatten(0,p.shape)
        owner = p.argmax(1)
        for hard in (False,True):
            pred,g = sampling_prediction(model,t*x,t,clock,hard)
            if hard:
                expected = late.autoencoder.decode(f[torch.arange(len(x),device=x.device),owner])
                expected_gate = torch.nn.functional.one_hot(owner,p.size(1)).to(p)
            else:
                expected = (p[:,:,None]*y).sum(1)
                expected_gate = p
            torch.testing.assert_close(g,expected_gate,rtol=0,atol=0)
            torch.testing.assert_close(pred,expected)
            key = 'hard_delta' if hard else 'soft_delta'
            delta[key] = max(delta[key],float((pred-expected).abs().max()))
    return delta


def seams(clean,sequence,factor,seed,arm,start):
    # Cross-flow metrics use vector norms. Convert RMS over channels to a radius.
    tracks = sequence.cpu().double().unsqueeze(0)
    radius = math.sqrt(sequence.size(1))/factor
    model = copy.deepcopy(clean).cpu().double().eval()
    summary,edges = trajectory(model,tracks,radius)
    if start is not None and len(edges)!=len(start):
        raise ValueError('Switch count changed')
    if not edges:
        # With no handoffs, the seam statistics are undefined.
        row, = summary
        stats = dict(seed=seed,arm=arm,tracks=digest(tracks),failed=row['hard_bad'],
                     hard=row['hard'],soft=row['soft'],hard_max=row['hard_max'],
                     switches=0,valid=0,interrupted=0,fail=0,tie_fail=0,failed_owner=0,
                     both_ok=0,across_bad=0,policy='hermite')
    else:
        tie, = [r for r in probe({'base':model},tracks,factor) if r['policy']=='hermite']
        tie.pop('tag')
        stats = summarize(seed,arm,tracks,summary,edges,tie,edges if start is None else start)
        stats['both_ok'] = len(edges)-stats['fail']
    if arm in ('original','v7'):
        for key in ('rescued','persistent','damaged'):
            stats.pop(key,None)
    stats.update(frames=len(sequence),active=summary[0]['active'],radius=radius)
    return stats,edges


@torch.no_grad()
def evaluate(tag,source,seed,mode,data,device,extra=None,*,suite=None):
    from join_ks import arms,dataset,models
    prefix = OUT/tag/f'ks_{mode}_{seed}'
    flow_path = prefix.with_name(prefix.name+'_flow.csv')
    sample_path = prefix.with_name(prefix.name+'_samples.csv')
    for path in (flow_path,sample_path):
        if path.exists():
            raise FileExistsError(path)
    expected = ['v7'] if mode=='v7' else list(arms(mode))
    if extra:
        expected = ['start','difference']+(['calibrated'] if mode=='diffusion' else [])
    if suite is None:
        experiments = models(source,data,seed,mode,device,extra=extra)
    else:
        expected,experiments = suite
    raw = dataset(data)
    records,samples = [],[]
    start = None
    for arm,clean,net,clock,center,scale in experiments:
        if arm!=expected[len(records)] or (net is None)!=(mode=='clean'):
            raise ValueError((mode,arm,'unexpected evaluation arm'))
        center,scale = center.to(device),scale.to(device)
        clean.eval()
        model = clean if net is None else net.eval()
        split = 0. if net is None else float(clock)
        if not 0<=split<.99:
            raise ValueError('Invalid switch time')
        sequence,test,truth,factor = fields(raw,center,scale)
        checks = verify(model,clean,test[:96],split)
        meta = dict(mode=mode,seed=seed,arm=arm,**checks)
        scores = {}
        for readout,hard in [('soft',False),('hard',True)]:
            rec = reconstruct(model,test,hard)
            if not torch.isfinite(rec).all():
                raise FloatingPointError((mode,arm,readout))
            scores[readout+'_nrmse'] = (rec-test).square().mean().sqrt().item()*factor
            if net is None:
                continue
            for draw in DRAWS:
                noise = torch.randn((SAMPLES,test.size(1)),generator=torch.Generator().manual_seed(draw))
                generated,_ = sample(net,noise.to(center.device),split,hard)
                if not torch.isfinite(generated).all():
                    raise FloatingPointError((mode,arm,readout,draw))
                samples.append(dict(**meta,readout=readout,draw=draw,n=SAMPLES,steps=100,
                                    initial=digest(noise),switch=split,
                                    w1=generation_distance(truth,generated)*factor))
        if arm=='start':
            frozen = {k:v.detach().cpu().clone() for k,v in clean.state_dict().items()
                      if k.startswith(('moe.gate.','autoencoder.encoder.','autoencoder.time_embed.'))}
        if start is not None:
            state = clean.state_dict()
            if any(not torch.equal(v,state[k].cpu()) for k,v in frozen.items()):
                raise ValueError('Changed routing parameters')
        stats,edges = seams(clean,sequence,factor,seed,arm,start)
        if arm=='start':
            start = edges
        records.append({**meta,**scores,**stats,'n_test':len(test),'score_scale':factor,
                        'scale':scale.item(),'center':digest(center)})
        print(mode,arm,scores,stats['switches'],stats['fail'],stats['tie_fail'],flush=True)
    if [r['arm'] for r in records]!=expected or len({r['tracks'] for r in records})!=1:
        raise ValueError('Missing arms or mismatched test tracks')
    flow_path.parent.mkdir(exist_ok=True,parents=True)
    table(flow_path,records)
    if samples:
        table(sample_path,samples)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('source')
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--mode',choices=('diffusion','clean','v7'),required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--extra')
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    evaluate(**vars(p.parse_args()))
