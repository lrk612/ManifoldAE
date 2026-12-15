"""Replay the most distant confirmed refined Top1 crossing under fixed physical inputs."""
import argparse

import torch
import numpy as np

from basin_fit import key,model
from basin_refine import refined
from basin_tangent import trained
from chord_base import dataset
from chord_train import model as parent
from flow_test import heldout
from island_draw import TEST
from island_fit import model as split
from join_collision import Lorenz
from origin_fit import digest
from pilot import OUT
from report import rows,table
from sector_split_eval import readout,band


def worst(root):
    files = sorted(root.glob('lorenz_*_diffusion_*/*_charts.csv'))
    if len(files)!=9:
        raise ValueError('Incomplete diffusion tests')
    return max(((p.parent,r) for p in files for r in rows(p) if r['arm']=='refined' and
                int(r['confirmed']) and int(r['restart_both_top'])),key=lambda a:float(a[1]['restart_distance']))


@torch.no_grad()
def run(tag):
    folder,row = worst(OUT/'basinCompare')
    name,d,s,mode,t = folder.name.split('_')
    d,s,t,k = map(int,(d,s,t,row['expert']))
    ds = dataset(d)
    tracks = heldout(ds,TEST).double()
    oracle = Lorenz(ds,tracks,TEST)
    i,j = [int(row['top_'+f]) for f in ('first','second')]
    u,v = float(row['restart_u']),float(row['restart_v'])
    raw = np.stack([oracle.curve(i,True)(u),oracle.curve(j,True)(v)])
    x = torch.from_numpy((raw-oracle.stats[0])/oracle.stats[1])@oracle.pr.T
    tr = ds.high
    radius = float((tr-tr.mean(0)).square().sum(1).mean().sqrt())
    distance = float((x[0]-x[1]).norm())/radius
    if abs(distance-float(row['restart_distance']))>1.e-9:
        raise ValueError('Changed physical pair')
    trained_root = OUT/'basinRefine'/folder.name
    ck = torch.load(trained_root/'final.pth',map_location='cpu',weights_only=True)
    ancestor = ck['parents'][k]
    meta = dict(data_seed=d,seed=s,phase=mode,test_seed=TEST,trial=t,first=i,second=j,u=u,v=v,
                distance=distance,point=digest(x),expert=k,ancestor=ancestor)
    case = dict(first=model(OUT/'basinFit'/key(name,d,s,mode,0),name),
                stress=model(OUT/'basinFit'/folder.name,name),
                tangent=trained(OUT/'basinTangent'/folder.name,name),
                quarter=parent('chordFit',d,s,mode,'quarter'),
                island=split('islandFit',d,s,mode,'island'),
                refined=refined(trained_root,name))
    result = []
    for arm,net in case.items():
        net.double()
        h,score,err,soft = readout(net,x,1/radius)
        win = score.argmax(1)
        gap = score.amax(1,keepdim=True)-score
        candidate = band(score)
        if arm in ('stress','refined','tangent') and not (win==(k if arm=='refined' else ancestor)).all():
            raise ValueError('Different parent chart')
        h0 = net.autoencoder.encode(.99*tr.double(),x.new_full((len(tr),1),.99))
        mask = band(net.moe.gate(h0))
        for expert,f in enumerate(net.moe.experts):
            z = f.encoder(h)
            y = net.autoencoder.decode(f.decoder(z))
            take = mask[:,expert]
            nearest = torch.cdist(x,tr[take].double()).amin(1)/radius if take.any() else [None]*2
            item = dict(**meta,arm=arm,chart=expert,train_count=int(take.sum()),
                        code_gap=float((z[0]-z[1]).norm()),decoded_gap=float((y[0]-y[1]).norm())/radius)
            if arm=='refined' and expert==k and item['code_gap']>=1.e-10:
                raise ValueError('Contact not recovered')
            for point in (0,1):
                a = nearest[point]
                result.append(dict(**item,side=point,winner=int(win[point]),top=int(win[point]==expert),
                                   candidate=int(candidate[point,expert]),gap=float(gap[point,expert]),
                                   error=float(err[point,expert]),nearest=float(a) if a is not None else '',
                                   z1=float(z[point,0]),z2=float(z[point,1])))
    dest = OUT/tag
    dest.mkdir(exist_ok=True,parents=True)
    if (dest/'case.csv').exists():
        raise FileExistsError(dest)
    table(dest/'case.csv',result)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
