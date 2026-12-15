"""Apply the identical connected-component teacher after Quarter on surfaces."""
import argparse
from copy import deepcopy

import torch

import island_surface as surface
from chord_draw import calibrated,sample_rows
from cross_derivative import feature
from island_fit import ARMS,teachers
from island_surface_draw import points,reconstruction
from join_train import fit
from origin_fit import digest
from pilot import OUT,load,prepare,save_state
from report import rows,table
from sector_split import teach
from sector_split_eval import check_gate


def train(tag,name,mode,seed,device,source='islandSurface'):
    folder = surface.location(tag,name,mode,seed)
    parent = surface.location(source,name,mode,seed)
    first = rows(parent/'training.csv')[-1]
    old = first['arm']
    if old not in ('quarter','difference'):
        raise ValueError('Incomplete source')
    base = surface.model(parent,name,old,device)
    x = prepare(name,1)[1].to(device).contiguous()
    if digest(x)!=first['observations']:
        raise ValueError('Observations changed')
    h = feature(base,x)
    scores = base.moe.gate(h)
    labels,screen = teachers(x,scores)
    folder.mkdir(parents=True,exist_ok=False)
    table(folder/'screen.csv',screen)
    if not labels:
        return
    records = []
    for arm in ARMS[1:]:
        net = deepcopy(base)
        parents = list(labels) if arm!='continue' else []
        if parents:
            teach(net,h,labels,arm,seed)
        info = fit(net,x,seed,'difference')
        meta = dict(name=name,mode=mode,seed=seed,data_seed=1,arm=arm,source=source,source_arm=old)
        save_state(folder/f'{arm}.pth',dict(**meta,parents=parents,model=net.state_dict()))
        other = surface.model(folder,name,arm,device)
        torch.testing.assert_close(net.state_dict(),other.state_dict(),atol=0,rtol=0)
        lineage = net.moe.gate.parents.cpu() if parents else torch.arange(scores.size(1))
        check_gate(scores.cpu(),net.moe.gate(h).cpu(),lineage)
        records.append(dict(**meta,k=net.moe.n_experts,selected=len(labels),added=len(labels),branches=len(parents),
                            head_steps=2000 if parents else 0,parameters=sum(p.numel() for p in net.parameters()),
                            **info))
    table(folder/'training.csv',records)


@torch.no_grad()
def evaluate(tag,name,mode,seed,device,stage):
    folder = surface.location(tag,name,mode,seed)
    if not any(int(r['selected']) for r in rows(folder/'screen.csv')):
        return
    if stage=='audit':
        surface.audit(tag,name,mode,seed,workers=3)
        return
    if stage=='roots':
        from island_roots import run
        run(tag,name,mode,seed,12)
        return
    generate = stage=='generate'
    dest = folder/('samples.csv' if generate else 'reconstruction.csv')
    if dest.exists():
        raise FileExistsError(dest)
    training = rows(folder/'training.csv')
    if generate:
        if mode!='diffusion':
            raise ValueError(mode)
        ds,high,low,*_ = prepare(name,1)
        ds.high,ds.low = high,low
        parent = surface.location(training[0]['source'],name,mode,seed)
        start = load(name,str((parent/'initial').relative_to(OUT)),device)
        ck = surface.read('originP1',name,mode,seed,1)
    else:
        device = 'cpu'
        x = points(name,'scan',256)
    result = []
    for r in training:
        arm = r['arm']
        net = surface.model(folder,name,arm,device)
        if generate:
            sampler = calibrated(ds,ck,start,net,1,seed,device,timed=True)
            result.extend(dict(s,name=name,policy='timed') for s in
                          sample_rows(ds,sampler,1,seed,arm,device,timed=True))
        else:
            result.extend(dict(s,name=name,data_seed=1,seed=seed,arm=arm,mode=mode,
                               n=len(x),observations=digest(x)) for s in reconstruction(net.double(),x))
    table(dest,result)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('--dataset',choices=surface.SURFACES,required=True)
    p.add_argument('--mode',choices=surface.MODES,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--stage',required=True,choices=('train','audit','roots','generate','reconstruction'))
    args = p.parse_args()
    torch.set_num_threads(1)
    key = args.tag,args.dataset,args.mode,args.seed,args.device
    if args.stage=='train':
        train(*key)
    else:
        evaluate(*key,args.stage)
