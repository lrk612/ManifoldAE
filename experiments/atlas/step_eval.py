"""Check constant-domain chart corrections on unchanged temporal switches."""
import argparse
import copy
from pathlib import Path

import torch

from pilot import OUT,ROOT
from chart_step import variants
from chord_check import generation
from connected_fit import inputs
from core.phase2 import sampling_prediction
from held_pairs import check
from joint_eval import evaluate
from readout_eval import splits
from report import table
from transition_check import transition_check
from verify import encode,probabilities


@torch.no_grad()
def explicit(net,x,ts):
    # A heterogeneous post-switch batch checks time conditioning, including Hard.
    t = torch.linspace(ts,.99,len(x),device=x.device)[:,None]
    eps = torch.randn(x.shape,device=x.device,generator=torch.Generator(device=x.device).manual_seed(31))
    u = t*x+(1-t)*eps
    h = net.autoencoder.encode(u,t)
    p = probabilities(net.moe,net.moe.gate(h))
    y = []
    for e in net.moe.experts:
        z = e.encoder(h,t) if hasattr(e.encoder,'proposal') else e.encoder(h)
        y.append(net.autoencoder.decode(e.decoder(z)))
    y = torch.stack(y,1)
    soft,w = net(u,t)
    hard,g = net(u,t,hard=True)
    pred = (p[:,:,None]*y).sum(1)
    top = p.argmax(1)
    torch.testing.assert_close(soft,pred,atol=5.e-5,rtol=5.e-5)
    torch.testing.assert_close(w[:,:,0],p)
    torch.testing.assert_close(hard,y[torch.arange(len(x),device=x.device),top])
    torch.testing.assert_close(g[:,:,0],torch.nn.functional.one_hot(top,p.shape[1]).to(p))
    return float((soft-pred).abs().max())


@torch.no_grad()
def same_cover(models,x,ts):
    reference = None
    result = {}
    t = x.new_full((len(x),1),.99)
    for tag,net in models.items():
        h = encode(net,x)
        scores = net.moe.gate(h)
        if reference is None:
            reference = scores
        elif not torch.equal(scores,reference):
            raise ValueError('Modified chart assignments.')
        f,p = net.moe.expert_outputs(h)
        y = net.autoencoder.decode(f.flatten(0,1)).unflatten(0,p.shape)
        mixed,w = sampling_prediction(net,.99*x,t,ts)
        ref = (p[:,:,None]*y).sum(1)
        torch.testing.assert_close(p,w)
        torch.testing.assert_close(mixed,ref,atol=5.e-5,rtol=5.e-5)
        result[tag] = float((mixed-ref).abs().max())
    return result


@torch.no_grad()
def run(cfg,builder=variants):
    folder = OUT/cfg.tag
    folder.mkdir(parents=True,exist_ok=True)
    dest = folder/('samples.csv' if cfg.sample else 'tests.csv')
    if dest.exists():
        raise FileExistsError(dest)
    net,_,x,scale,ts,ds = inputs(cfg)
    ref = net.eval().requires_grad_(False)
    models,log = builder(ref,x)
    if cfg.sample:
        table(dest,generation(cfg,models,ds,scale,ts))
        return
    table(folder/'strength.csv',log)
    noisy = {k:explicit(m,x[:128],ts) for k,m in models.items()}
    rows,pairs = [],[]
    for split,tracks in splits(cfg,ds):
        clean = same_cover(models,tracks.flatten(0,1)[:256],ts)
        for row in evaluate(cfg.name,models,tracks,scale,x,2):
            tag = row['tag']
            model = models[tag]
            stats = transition_check(model,tracks,scale)
            if row['fixed']!=row['retained'] or row['added'] or row['switches']!=stats.pop('switch_count'):
                raise ValueError('Switch locations changed.')
            detail = list(check(copy.deepcopy(model).double(),x.double(),tracks.flatten(0,1).double()))
            if tag=='base':
                counts = [(d['train_pairs'],d['test_pairs'],d['cross_pairs']) for d in detail]
            elif counts!=[(d['train_pairs'],d['test_pairs'],d['cross_pairs']) for d in detail]:
                raise ValueError('Support changed.')
            pairs.extend(dict(name=cfg.name,tag=tag,split=split,**d) for d in detail)
            bad = [sum(d[k+'_bad'] for d in detail) for k in ('train','test','cross')]
            fail = row['switches']-row['both']
            print(split,tag,'secants',bad,'near',row['actual_bad'],'failed',fail,
                  'hard',row['hard'],'c1',stats['transition_c1_max'],flush=True)
            rows.append(dict(split=split,**row,**stats,fail=fail,soft_check=clean[tag],noisy_check=noisy[tag]))
    table(folder/'pairs.csv',pairs)
    table(dest,rows)


def arguments(observed=False,parser=None):
    p = parser or argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=('ks','lorenz'))
    p.add_argument('tag')
    p.add_argument('start')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--seeds',type=int,nargs='+',default=[20261220,20261222,20261223])
    p.add_argument('--sample',action='store_true')
    p.add_argument('--device',default='cuda')
    if observed:
        p.add_argument('--observed',action='store_true')
    torch.set_num_threads(1)
    return p.parse_args()


if __name__=='__main__':
    run(arguments())
