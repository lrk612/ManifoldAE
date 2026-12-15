"""Paired risk calibration and coverage diagnostics. No test inputs are used by fit()."""
import argparse
import torch

from basin_fit import key,model
from basin_refine import refined
from basin_scan import source,winners
from chord_draw import timed_weights
from echo_gate import cycle,fit,penalty,risk
from flow_test import heldout
from island_draw import TEST
from island_fit import model as original
from island_surface_draw import points
from origin_fit import digest
from pilot import OUT
from report import rows,table
from sector_split_eval import band
from verify import encode


def network(name,data_seed,seed,mode,base):
    pool = rows(OUT/'basinScan'/f'{name}_{data_seed}_{seed}'/'scores.csv')
    trial = winners(pool,mode)['stress']
    stem = key(name,data_seed,seed,mode,trial)
    if base=='island' and name=='lorenz':
        return original('islandFit',data_seed,seed,mode,'island').double(),0
    if base=='refined' and name=='lorenz':
        return refined(OUT/'basinRefine'/stem,name).double(),trial
    if base=='stress':
        return model(OUT/'basinFit'/stem,name).double(),trial
    raise ValueError((name,base))


def account(x,y,s,r):
    g = timed_weights(s,x.new_full((len(x),1),.99))
    winner = s.argmax(1)
    if not torch.equal(g.argmax(1),winner):
        raise ValueError('Timed policy changed winner')
    hard = y[torch.arange(len(x)),winner]
    def rms(z):
        return float((z-x).square().sum(1).mean().sqrt()/r)
    return rms((g[:,:,None]*y).sum(1)),rms(hard)


def diagnose(net,x,w,scale,r):
    result = []
    for p in x.split(512):
        h = encode(net,p)
        s = net.moe.gate(h)
        delta,y = cycle(net.autoencoder,net.moe.experts,h)
        err = (y-p[:,None]).norm(dim=2)/r
        result.append((s,y,err,*[risk(delta,w,scale,a) for a in ('cycle','metric')]))
    return [torch.cat(part) for part in zip(*result)]


def checks(net,x,w,scale,r,tracks):
    from echo_edges import build
    tests = build(x,tracks)
    s,y,err,raw,metric = diagnose(net,x,w,scale,r)
    u,v = account(x,y,s,r)
    records = []
    mask = band(s)
    for arm,e in [('cycle',raw),('metric',metric),('oracle',err)]:
        change = s-penalty(e)
        p,q = account(x,y,change,r)
        record = tests(err,s,change)
        # The oracle substitutes true errors for diagnostics only.
        truth,pred = err[mask]>.05,e[mask]>.05
        record.update(arm=arm,observations=digest(x),prior=digest(s),
                      before_soft=u,before_hard=v,soft=p,hard=q,
                      max_cost=float(1-s.softmax(1)[torch.arange(len(s)),change.argmax(1)].min()),
                      candidates=int(mask.sum()),invalid=int(truth.sum()),
                      flagged=int(pred.sum()),detected=int((pred&truth).sum()),
                      risk_mae=float((e[mask]-err[mask]).abs().mean()))
        records.append(record)
    return records


def slug(name,data_seed,seed,mode,base):
    return f'{name}_{data_seed}_{seed}_{mode}_{base}'


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('name')
    p.add_argument('data_seed',type=int)
    p.add_argument('seed',type=int)
    p.add_argument('mode',choices=('diffusion','clean'))
    p.add_argument('base',choices=('stress','refined','island'))
    return p


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,base):
    path = OUT/tag/(slug(name,data_seed,seed,mode,base)+'.csv')
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():
        raise FileExistsError(path)
    ds = source(name,data_seed)
    net,trial = network(name,data_seed,seed,mode,base)
    x = ds.high.contiguous().double()
    w,scale,r = fit(net,x)
    group = dict(name=name,data_seed=data_seed,seed=seed,mode=mode,base=base,
                 trial=trial,weight=digest(w),scale=float(scale),radius=float(r))
    def probe(v,tracks,part):
        radius = r if part!='mesh' else (v-v.mean(0)).square().sum(1).mean().sqrt()
        return [dict(**group,part=part,**rec) for rec in checks(net,v,w,scale,radius,tracks)]
    records = probe(x,0,'train')
    if name=='lorenz':
        records += probe(heldout(ds,TEST).flatten(0,1).double(),10,'test')
    else:
        records += probe(points(name,'mesh',4096 if name=='circle' else 64).double(),0,'mesh')
    table(path,records)


if __name__=='__main__':
    torch.set_num_threads(1)
    run(**vars(arguments().parse_args()))
