"""按原始时轴准备 11 组时间序列。python -m timeseries.data [数据集或类别]。"""

import argparse
from pathlib import Path

import numpy as np

from .filtering import screen

ROOT = Path(__file__).resolve().parents[1] / 'data' / 'timeseries'
GROUPS = {
    'delay': ('ausgrid', 'london', 'pedestrian', 'solar', 'traffic'),
    'single': ('appliances', 'etth1', 'ettm1', 'weather'),
    'cnn': ('camel', 'sdwpf'),
}
GROUP = {name: group for group, names in GROUPS.items() for name in names}


def prepare(name, root=ROOT):
    """写出筛选后的观测和原始编号。CAMELSH 使用原始站点文件和保留索引。"""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if name == 'camel':
        from .camel import prepare as prepare_camel
        keep, reasons = prepare_camel(root)
        ids = np.array([p.stem for p in sorted((root / name).glob('*.npz'))])
    else:
        from .sources import read_raw
        x, ids = read_raw(name, root / 'raw')
        if GROUP[name] == 'single':
            keep, reasons = np.arange(1), np.array([''])
        else:
            keep, reasons = screen(name, x, 24)
        pending = root / f'{name}.tmp.npz'
        np.savez(pending, x=np.ascontiguousarray(x[:, keep]), nodes=ids[keep], sites=keep)
        pending.replace(root / f'{name}.npz')
    if GROUP[name] == 'single':
        print(f'{name}  frames={len(x)}  variables={x.shape[2]}')
        return keep, reasons
    missing = reasons == 'no_train_window'
    print(f'{name}  total={len(ids)}  no_window={missing.sum()}  kept={len(keep)}')
    for j in np.flatnonzero((reasons != '') & ~missing):
        print(f'  excluded {ids[j]}  {reasons[j]}')
    return keep, reasons


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('system', choices=(*GROUP, *GROUPS, 'all'), nargs='?', default='all')
    system = parser.parse_args().system
    for name in GROUP if system == 'all' else GROUPS.get(system, [system]):
        prepare(name)
