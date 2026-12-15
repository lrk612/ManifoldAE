"""Independent derivative and noise probes for fixed trained chart networks."""
import argparse

import torch

from basin_fit import model,key
from basin_normal import measure
from basin_scan import checkpoint,source,MODES,winners
from chord_noise import evaluate
from flow_test import heldout
from island_draw import TEST
from origin_fit import BottleneckNet,digest
from pilot import OUT,smooth
from report import rows,table


@torch.no_grad()
def run(tag,name,data_seed,seed,mode):
    dest = OUT/tag/f'{name}_{data_seed}_{seed}_{mode}.csv'
    if dest.exists():
        raise FileExistsError(dest)
    pool = rows(OUT/'basinScan'/f'{name}_{data_seed}_{seed}'/'scores.csv')
    selected = winners(pool,mode)
    work = [('basinFit',i) for i in dict.fromkeys(selected.values())]
    if name=='lorenz':
        work.append(('basinReset',selected['local']))
        ds = source(name,data_seed)
        x = heldout(ds,TEST).flatten(0,1).double()
        radius = float((ds.high-ds.high.mean(0)).square().sum(1).mean().sqrt())
        projection = torch.from_numpy(ds.projection_matrix).double()
        draw = 451189
        eps = torch.randn(x.shape,generator=torch.Generator().manual_seed(draw),dtype=x.dtype)
        early = smooth(BottleneckNet(64),18.)
        early.load_state_dict(checkpoint(name,data_seed,seed,mode)['model'])
        early.double().eval()
    records = []
    for root,trial in work:
        folder = OUT/root/key(name,data_seed,seed,mode,trial)
        row, = rows(folder/'training.csv')
        net = model(folder,name).double()
        if name=='lorenz':
            result = dict(n=len(x),test_seed=TEST,observations=digest(x),draw=draw,
                          directions=digest(eps),projection=digest(projection),
                          **evaluate(early,net,x,projection,eps,radius))
        else:
            result = measure(net,name)
        records.append(dict(name=name,data_seed=data_seed,seed=seed,mode=mode,trial=trial,
                            arms=row['arms'],**result))
    dest.parent.mkdir(exist_ok=True,parents=True)
    table(dest,records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('name')
    p.add_argument('data_seed',type=int)
    p.add_argument('seed',type=int)
    p.add_argument('mode',choices=MODES)
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
