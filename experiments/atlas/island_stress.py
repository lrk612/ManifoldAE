"""Can the existing graph-distortion rule flag difficult initial partitions?"""
import argparse
import math

from chord_base import dataset
from cover import choose
from holdout import neighborhood
from origin_fit import digest
from pilot import OUT,prepare
from report import table


def run(tag,name,data_seed):
    dest = OUT/tag/f'{name}_{data_seed}.csv'
    if dest.exists():
        raise FileExistsError(dest)
    x = dataset(data_seed).high if name=='lorenz' else prepare(name,data_seed)[1]
    nn = neighborhood(x.numpy(),2)[0] if name=='lorenz' else 40
    records = []
    for seed in (11,17,23):
        for k in (4,8):
            accepted,[(count,worst)] = choose(x.numpy(),2,seed,nn,factors=(k//2,))
            if count!=k:
                raise ValueError(count)
            records.append(dict(name=name,data_seed=data_seed,seed=seed,observations=digest(x),
                                nn=nn,k=k,worst=worst if math.isfinite(worst) else '',
                                accepted=int(accepted==k)))
    dest.parent.mkdir(parents=True,exist_ok=True)
    table(dest,records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('--name',required=True)
    p.add_argument('--data-seed',type=int,default=1)
    run(**vars(p.parse_args()))
