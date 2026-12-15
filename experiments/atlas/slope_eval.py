"""Evaluate learned experts. Physical coordinates and equations appear only in audits."""
from collections import defaultdict

import torch

from echo_eval import install
from echo_merge import draw
from report import rows,table
from slope_fit import OUT,arguments,digest,key,restore,source
from slope_flow import ARMS
from slope_run import JETS,comparison


@torch.no_grad()
def shape(net,ds,folder,meta):
    from ability_surface import measure as geometry
    from basin_fold import scan
    from echo_stress import measure as offset
    from span_head import disk,fit,measure

    x = ds.high.contiguous().double()
    w,s,r = fit(net,x)
    mesh = disk._mesh('klein',384)
    points = torch.from_numpy(mesh[0]@ds.projection_matrix.T)
    summary = measure(net,points,w,s,r,mesh[4])
    if install(net,x,'metric')['weight']!=meta['weight']:
        raise ValueError('Different trained metric')
    table(folder/'summary.csv',[dict(**meta,**v,n=384) for v in summary])
    lift = torch.from_numpy(ds.projection_matrix.T).double()
    fine = offset(net,512,lift)
    table(folder/'fine.csv',[dict(**meta,grid=512,**v) for v in fine])
    with torch.enable_grad():
        fold = scan(net,'klein',meta['data_seed'],meta['seed'],meta['phase'],meta['trial'],384)
    table(folder/'fold.csv',[{**meta,**v} for v in fold])
    coarse,regions = geometry(net,'klein',meta['data_seed'])
    table(folder/'coarse.csv',[{**meta,**coarse}])
    table(folder/'domains.csv',[{**meta,**v} for v in regions])


@torch.no_grad()
def pairs(args,folder,ds,arms=ARMS):
    from slope_pairs import evaluate
    name,data_seed,seed,mode,trial = args
    data = defaultdict(list)
    for update in arms:
        net = restore(args,update)
        info = install(net,ds.high.contiguous().double(),'metric')
        meta = dict(name=name,stem=key(*args),data_seed=data_seed,seed=seed,phase=mode,trial=trial,
                    update=update,weight=info['weight'],test_seed=451195)
        result = evaluate(net,ds,data_seed,seed,mode,451195)
        for label,g in result.items():
            data[label].extend({**v,**meta} for v in ([g] if label=='summary' else g))
        print(update,result['summary']['top_over10'],flush=True)
    for label,group in data.items():
        if group:
            table(folder/(label+'.csv'),group)


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial,arm,device='cuda'):
    args = name,data_seed,seed,mode,trial
    group = key(*args)
    folder = OUT/tag/(group+'_'+arm)
    ds = source(name,data_seed)
    folder.mkdir(parents=True,exist_ok=False)
    if tag in ('slopePair','slopeJPair'):
        pairs(args,folder,ds,comparison(data_seed) if tag=='slopeJPair' else ARMS)
        return
    net = restore(args,arm)
    if arm!='head':
        status = rows(OUT/('slopeJet' if arm in JETS else 'slopeFit')/folder.name/'training.csv')
        if not status or {v['observations'] for v in status}!={digest(ds.high.contiguous())}:
            raise ValueError('Wrong training observations')
        weight = status[0]['weight']
    if tag in ('slopeDraw','slopeJDraw'):
        draw(folder,ds,net,*args,arm,device)
        if arm!='head' and {r['weight'] for r in rows(folder/'samples.csv')}!={weight}:
            raise ValueError('Sampler metric mismatch')
    elif tag in ('slopeShape','slopeJShape'):
        meta = dict(name=name,stem=group,data_seed=data_seed,seed=seed,phase=mode,trial=trial,
                    update=arm,weight=weight)
        shape(net,ds,folder,meta)
    else:
        raise ValueError(tag)


if __name__=='__main__':
    p = arguments()
    p.add_argument('arm',choices=[*ARMS,*JETS,'all'])
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
