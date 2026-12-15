"""Trace an unstable paired draw through the production Euler update without clipping."""
import argparse

import numpy as np
import torch

from ability_fit import checkpoint
from chord_draw import calibrated
from island_surface import location,model
from join_train import network
from origin_charts import read
from origin_fit import digest
from pilot import OUT,load,prepare
from report import rows,table
from core import phase2


def reference(arm):
    if arm=='restart':
        return 'islandRestart'
    return 'islandTransfer' if arm=='island' else 'islandSurface'


def path(net,ds,z,hard,switch):
    pred,owners = [],[]
    def predict(x,t):
        y,g = phase2.sampling_prediction(net,x,t,switch,hard)
        pred.append(torch.stack([x.double().norm(dim=1),y.double().norm(dim=1)]))
        owners.append(g.argmax(1) if g is not None else x.new_full((len(x),),-1,dtype=torch.long))
        return y,g
    out = phase2.euler(net,ds,predict,z,'x',len(z),100,False,.01,False,512)[0]
    return out,torch.stack(pred).cpu().numpy(),torch.stack(owners).cpu().numpy()


def statistics(r):
    return dict(median=np.median(r),p99=np.quantile(r,.99),maximum=r.max(),
                over10=int((r>10).sum()),over100=int((r>100).sum()))


@torch.no_grad()
def run(tag,arm,device,seed=23,draw=20261129):
    name = 'torus'
    folder = OUT/tag
    folder.mkdir(exist_ok=True,parents=True)
    dest = folder/f'{arm}.csv'
    if dest.exists():
        raise FileExistsError(dest)
    ds,high,low,*_ = prepare(name,1)
    ds.high,ds.low = high,low
    key = name,'diffusion',seed
    source = location(reference(arm),*key)
    start = (checkpoint(name,seed) if arm=='restart' else
             str((location('islandSurface',*key)/'initial').relative_to(OUT)))
    clean = (network('joinDiff',name,seed,'difference',device) if arm=='restart'
             else model(source,name,arm,device))
    net = calibrated(ds,read('originP1',*key,1),load(name,start,device),clean,1,seed,device,timed=True)
    z = torch.randn((5000,64),generator=torch.Generator().manual_seed(draw))
    ref = [r for r in rows(source/'samples.csv') if r['arm']==arm and int(r['draw'])==draw]
    if len(ref)!=2 or any(r['initial']!=digest(z) or float(r['switch'])!=net.switch_time for r in ref):
        raise ValueError('Different sampling conditions')
    records = []
    traces = {}
    # Only the clock changes in the diagnostic. No weights or samples are edited.
    switches = [('trained',net.switch_time),('late',.90),('global',1.)]
    for clock,t0 in switches:
        for hard in ((False,True) if clock!='global' else (False,)):
            mode = 'hard' if hard else 'soft'
            out,norms,winners = path(net,ds,z,hard,t0)
            projected = ds.project_down(out.cpu().numpy())
            r = np.linalg.norm(projected.astype(float),axis=1)
            j = int(r.argmax())
            bound = np.maximum(0,r-np.linalg.norm(low.numpy(),axis=1).max()).mean()
            t = torch.linspace(.01,.99,100,device=device).cpu().numpy()
            meta = dict(name=name,seed=seed,arm=arm,draw=draw,mode=mode,clock=clock,
                        switch=t0,initial=digest(z),worst=j,**statistics(r),w1_lower=bound)
            if clock=='trained':
                item, = [r for r in ref if r['mode']==mode]
                meta['w1'] = float(item['w1'])
            traces[clock,mode] = norms
            for i,time in enumerate(t):
                records.append(dict(**meta,step=i+1,time=time,expert=int(winners[i,j]),
                                    input=norms[i,0,j],prediction=norms[i,1,j],
                                    max_input=norms[i,0].max(),max_prediction=norms[i,1].max(),
                                    outliers=int((norms[i,1]>10).sum())))
            print(clock,mode,meta['maximum'],meta['over10'],flush=True)
    for (clock,mode),norms in traces.items():
        until = dict(switches)[clock]
        if not np.array_equal(norms[t<until],traces['global','soft'][t<until]):
            raise ValueError('Early predictions changed')
    table(dest,records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('--arm',choices=('difference','quarter','island','restart'),required=True)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
