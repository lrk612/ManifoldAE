"""Check whether descendants separately cover the sides of old graph breaks."""
import argparse

import numpy as np
import torch

from chord_base import dataset
from flow_test import heldout
from island_fit import model,triggered
from island_scan import components,graphs
from pilot import OUT
from report import table
from sector_split_eval import band,check_gate,readout


def paired(labels,support,valid):
    # All main-to-rest combinations, without a quadratic distance matrix.
    if not support.any(1).all() or (valid&~support).any() or support.shape[1] not in (1,2):
        raise ValueError('Lost or spurious descendant')
    a,b = labels==0,labels>0
    def opposite(ok):
        if ok.shape[1]==1:
            return 0
        only = ok&(support.sum(1)==1)[:,None]
        return int(only[a].sum(0)@only[b].sum(0)[::-1])
    return dict(main=int(a.sum()),rest=int(b.sum()),pairs=int(a.sum()*b.sum()),
                separated=opposite(support),accurate=opposite(valid),covered=int(valid.any(1).sum()))


@torch.no_grad()
def run(tag,data_seed,test_seed,root='islandFit'):
    folder = OUT/tag
    folder.mkdir(exist_ok=True,parents=True)
    dest = folder/f'd{data_seed}_{test_seed}.csv'
    if dest.exists():
        raise FileExistsError(dest)
    ds = dataset(data_seed)
    train = ds.high
    radius = float((train-train.mean(0)).square().sum(1).mean().sqrt())
    x = heldout(ds,test_seed).flatten(0,1).double()
    graph = dict(graphs(x,(8,)))[8]
    records,example = [],[]
    for mode in ('diffusion','clean'):
        for seed in (11,17,23):
            key = root,data_seed,seed,mode
            _,ref,err,_ = readout(model(*key,'quarter').double(),x,1/radius)
            old = band(ref)
            groups = [components(graph,m.numpy())[0] for m in old.T]
            for arm in ('quarter','axis','island'):
                if arm=='quarter' or not triggered(*key):
                    s,error,lineage = ref,err,torch.arange(ref.size(1))
                else:
                    net = model(*key,arm).double()
                    _,s,error,_ = readout(net,x,1/radius)
                    lineage = net.moe.gate.parents
                    check_gate(ref,s,lineage)
                for j,labels in enumerate(groups):
                    child = lineage==j
                    mask = old[:,j]
                    active = band(s[mask])[:,child]
                    valid = active&(error[mask][:,child]<=.05)
                    row = paired(labels[mask.numpy()],active.numpy(),valid.numpy())
                    records.append(dict(data_seed=data_seed,test_seed=test_seed,mode=mode,
                                        seed=seed,arm=arm,expert=j,children=int(child.sum()),**row))
                    # Preselected diagnostic case. Native coordinates are evaluation only.
                    if (data_seed,test_seed,mode,seed,j)==(452001,451177,'diffusion',17,5):
                        ids = np.flatnonzero(mask.numpy())
                        if arm=='quarter':
                            xyz = ds.project_down(x[mask].numpy())
                            example = [dict(point=i,x=round(a,7),y=round(b,7),z=round(c,7),
                                            component=int(labels[i])) for i,(a,b,c) in zip(ids,xyz)]
                        for out,c,v in zip(example,active.numpy(),valid.numpy()):
                            out[arm] = int(np.argmax(c)) if c.sum()==1 else 2
                            out[arm+'_ok'] = int(v.any())
    table(dest,records)
    if example:
        table(folder/'example.csv',example)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('--data-seed',type=int,required=True)
    p.add_argument('--test-seed',type=int,required=True)
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
