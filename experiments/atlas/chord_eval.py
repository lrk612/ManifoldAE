"""Compare matched Lorenz charts at identical switches and physical contacts."""
import argparse

import torch

from chord_base import dataset
from chord_seams import partition
from chord_train import AIM,ARMS,MARGIN,RISK,model
from pilot import OUT
from sector_split_eval import audit


def evaluate(tag,root,data_seed,seed,mode,test_seed,arms):
    if arms[0]!='difference' or len(arms)!=len(set(arms)):
        raise ValueError('Expected distinct models starting from Difference')
    ds = dataset(data_seed)
    folder = OUT/tag/f'd{data_seed}'/mode/f'test{test_seed}'
    models = ((arm,model(root,data_seed,seed,mode,arm)) for arm in arms)
    audit(folder,seed,models,ds,ds.high,test_seed,partition)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('root')
    p.add_argument('--data-seed',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--test-seed',type=int,required=True)
    p.add_argument('--mode',choices=('clean','diffusion'),required=True)
    p.add_argument('--arms',choices=ARMS+RISK+MARGIN+AIM,nargs='+',default=ARMS)
    torch.set_num_threads(1)
    evaluate(**vars(p.parse_args()))
