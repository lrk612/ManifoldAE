"""Apply the same path diagnostic before inspecting any time order or held-out split."""
import argparse
from pathlib import Path

import torch

from pilot import OUT,ROOT,prepare
from coverage_probe import pde
from path_probe import inspect
from report import table


def run(cfg):
    pde.RAW = cfg.source/'data/raw'
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=True,parents=True)
    for name in cfg.names:
        path = dest/f'{name}.csv'
        if path.exists():
            raise FileExistsError(path)
        x = (pde.load_data(name)['diffusion_train'] if name in ('lo','cylinder','ks')
             else prepare(name,1)[1])
        idx = torch.randperm(len(x),generator=torch.Generator().manual_seed(1))
        tests = [dict(name=name,**r) for r in inspect(x[idx])]
        print(name,tests[0]['branches'],tests[1],flush=True)
        table(path,tests)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('names',nargs='+',choices=['circle','sphere','torus','mobius','klein',
                                               'lorenz','ks','lo','cylinder'])
    p.add_argument('--source',type=Path,default=ROOT)
    torch.set_num_threads(1)
    run(p.parse_args())
