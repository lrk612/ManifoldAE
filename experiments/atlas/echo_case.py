"""Follow the fixed, most distant refined Lorenz crossing through both cycle gates."""
import argparse

import numpy as np
import torch

from basin_case import TEST,Lorenz,dataset,heldout,worst
from chord_draw import timed_weights
from echo_gate import Echo,fit,penalty
from echo_probe import diagnose,network
from origin_fit import digest
from pilot import HERE,OUT
from report import rows,table
from sector_split_eval import band
from verify import encode


def verify(records,archive):
    """Match every original expert at both endpoints before accepting the replay."""
    old = {(int(r['side']),int(r['chart'])):r for r in archive if r['arm']=='refined'}
    prior = [r for r in records if r['arm']=='prior']
    if not prior or len(prior)!=len(old) or {(r['side'],r['chart']) for r in prior}!=old.keys():
        raise ValueError('Incomplete reference crossing')
    for r in prior:
        ref = old[r['side'],r['chart']]
        fixed = ('point','data_seed','seed','test_seed','trial','first','second','expert',
                 'winner','top','candidate')
        if (any(str(r[key])!=ref[key] for key in fixed) or
                not all(abs(r[key]-float(ref[key]))<1.e-9 for key in
                        ('u','v','distance','gap','error','code_gap','decoded_gap'))):
            raise ValueError('Different refined crossing or network')


def decision(scores,err,prior):
    """Both endpoints are distant. Sharing a chart is separate from own-point accuracy."""
    idx = torch.arange(2)
    win = scores.argmax(1)
    mask = band(scores)
    good = err<=.05
    shared = bool(mask.all(0).any())
    accurate = bool(good[idx,win].all())
    src,dst = win.tolist()
    pair = dict(src=src,dst=dst,distinct=int(src!=dst),accurate=int(accurate),shared=int(shared),
                isolated=int(src!=dst and not shared and accurate),
                winners_shared=int(mask[:,win].all()),both_ok=int(good[:,win].all()))
    weights = timed_weights(scores,scores.new_full((2,1),.99))
    if not torch.equal(weights.argmax(1),win):
        raise ValueError('Timed policy changed the winner')
    for i,k in enumerate(win.tolist()):
        point = dict(**pair,side=i,winner=k,changed=int(k!=prior[i]),
                     rescued=int(not good[i,prior[i]] and good[i,k]),
                     winner_error=float(err[i,k]),winner_ok=int(good[i,k]))
        for j in range(scores.size(1)):
            yield dict(**point,chart=j,top=int(j==k),candidate=int(mask[i,j]),
                       logit=float(scores[i,j]),gate=float(weights[i,j]),
                       gap=float(scores[i,k]-scores[i,j]),error=float(err[i,j]),over=int(not good[i,j]))


@torch.no_grad()
def run(tag):
    path = OUT/tag/'case.csv'
    if path.exists():
        raise FileExistsError(path)
    folder,row = worst(OUT/'basinCompare')
    name,d,s,mode,t = folder.name.split('_')
    d,s,t = map(int,(d,s,t))
    ds = dataset(d)
    net,trial = network(name,d,s,mode,'refined')
    if trial!=t:
        raise ValueError('Different cover')
    w,scale,r = fit(net,ds.high.contiguous().double())
    oracle = Lorenz(ds,heldout(ds,TEST).double(),TEST)
    i,j = int(row['top_first']),int(row['top_second'])
    u,v = float(row['restart_u']),float(row['restart_v'])
    raw = np.stack([oracle.curve(i,True)(u),oracle.curve(j,True)(v)])
    x = torch.from_numpy((raw-oracle.stats[0])/oracle.stats[1])@oracle.pr.T
    # Reproduce the archived training-radius reduction in its original precision.
    radius = float((ds.high-ds.high.mean(0)).square().sum(1).mean().sqrt())
    distance = float((x[0]-x[1]).norm())/radius
    if not abs(distance-float(row['restart_distance']))<1.e-9:
        raise ValueError('Changed physical pair')
    meta = dict(data_seed=d,seed=s,phase=mode,test_seed=TEST,trial=t,expert=int(row['expert']),
                point=digest(x),distance=distance,first=i,second=j,u=u,v=v,weight=digest(w),
                scale=float(scale),radius=float(r))
    h = encode(net,x)
    prior,y,err,cycle,metric = diagnose(net,x,w,scale,radius)
    # A code gap compares two inputs within one expert, never across charts.
    z = torch.stack([m.encoder(h) for m in net.moe.experts],1)
    code = (z[0]-z[1]).norm(dim=1)
    decoded = (y[0]-y[1]).norm(dim=1)/radius
    output = []
    for arm,risk in [('prior',None),('cycle',cycle),('metric',metric)]:
        scores = prior if risk is None else Echo(net,w,scale,arm)(h)
        if risk is not None:
            torch.testing.assert_close(scores,prior-penalty(risk))
        for item in decision(scores,err,prior.argmax(1)):
            a,k = item['side'],item['chart']
            output.append(dict(**meta,arm=arm,**item,cycle=float(cycle[a,k]),metric=float(metric[a,k]),
                               code_gap=float(code[k]),decoded_gap=float(decoded[k])))
    verify(output,rows(HERE/'results/basin_case.csv'))
    path.parent.mkdir(parents=True,exist_ok=True)
    table(path,output)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
