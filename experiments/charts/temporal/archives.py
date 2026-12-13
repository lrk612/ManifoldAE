"""补充样本只从外部预处理目录读取，不修改正式数据集清单。

--archive DIR 的常规输入是 DIR/data/<name>.npz，键 x 的形状为 (T, N, C)。
CAMELSH 站点和 LargeST 年度数组位于 DIR/source/data/{camel,large}/，
筛选后节点编号位于 DIR/data/<name>/sites.npy。PTB-XL 使用 DIR/raw/ptbxl.zip。
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

from timeseries.series import BasinSeries, Segments, Series, boundaries


class Stations(BasinSeries):
    """将连续片段编成索引，复用多站点数据集的抽样和分块测试。"""

    def __init__(self, root, name, device):
        self.name, self.device = name, device
        self.M = 24
        self.C = 12 if name == 'camel' else 1
        self.width = self.M * self.C
        sites = np.load(root / 'data' / name / 'sites.npy')
        self.N = len(sites)
        source = root / 'source' / 'data'
        if name == 'large':
            years = [np.load(source / name / f'{i}.npy', mmap_mode='r') for i in range(2017, 2022)]
            self.T = sum(a.shape[1] for a in years)

            def read(i):
                x = np.concatenate([a[i] for a in years])
                t = np.flatnonzero(x >= 0)
                return t, x[t, None].astype('f')

        else:
            self.T = 394488
            files = sorted((source / 'camel').glob('*.npz'))

            def read(i):
                with np.load(files[i]) as f:
                    return f['ticks'], np.ascontiguousarray(f['x'][:, : self.C])

        cuts = boundaries(self.T)

        def prepare(i):
            ticks, x = read(i)
            ok = np.isfinite(x).all(1)
            ticks, x = ticks[ok], x[ok]
            if not (np.diff(ticks) > 0).all():
                raise ValueError(f'Invalid timestamp order at station {i}')
            split = ticks.searchsorted(cuts)
            if split[1] < self.M:
                return None
            train = x[: split[1]].astype('d')
            std = train.std(0)
            std[std < 1.0e-10] = 1.0
            return ticks, ((x - train.mean(0)) / std).astype('f'), split

        self.offset = torch.arange(self.M, device=device)
        self.train, self.val, self.test = parts = [Segments() for _ in range(3)]
        self.values = np.empty((self.N * self.T, self.C), np.float32)
        count = 0
        with ThreadPoolExecutor(6) as pool:
            for first in range(0, self.N, 16):
                for j, row in enumerate(pool.map(prepare, sites[first : first + 16]), first):
                    if row is None:
                        continue
                    ticks, x, split = row
                    self.values[count : count + len(x)] = x
                    for part, l, r in zip(parts, split, split[1:]):
                        part.add(j, ticks[l:r], count + l, self.M)
                    count += len(x)
        self.values = self.values[:count]
        for part in parts:
            part.finish()


LEADS = 'I II III AVR AVL AVF V1 V2 V3 V4 V5 V6'.split()


def read_ecg(path):
    with ZipFile(path) as z:
        meta = next(f for f in z.namelist() if f.endswith('/ptbxl_database.csv'))
        prefix = meta[: -len('ptbxl_database.csv')]
        df = pd.read_csv(z.open(meta), usecols=['patient_id', 'strat_fold', 'filename_hr'])
        assert df.groupby('patient_id').strat_fold.nunique().max() == 1
        df = df.sort_values('strat_fold', kind='stable')
        assert len(df) == 21799 and not df.patient_id.isna().any()
        sizes = np.bincount(np.maximum(df.strat_fold - 8, 0))
        assert tuple(sizes) == (17418, 2183, 2198)
        x = np.empty((len(df), 5000, 12), dtype='<i2')
        for i, file in enumerate(df.filename_hr):
            stem = prefix + file
            rows = z.read(stem + '.hea').decode().splitlines()
            assert rows[0].split()[1:4] == ['12', '500', '5000']
            leads = [r.split() for r in rows[1:13]]
            assert [r[-1].upper() for r in leads] == LEADS
            assert all(r[1] == '16' and r[2] in ('1000.0(0)/mV', '1000(0)/mV') for r in leads)
            x[i] = np.frombuffer(z.read(stem + '.dat'), dtype='<i2').reshape(5000, 12)
            assert x[i].min() > -32768
        print('PTB-XL records', sizes.tolist(), 'unique patients', df.patient_id.nunique(), flush=True)
        return x.reshape(-1, 12), sizes * 5000


class ECG(Series):
    def __init__(self, path, device):
        self.name, self.device = 'ptbxl', device
        x, counts = read_ecg(path)
        self.T, self.N, self.C, self.M, self.width = len(x), 1, 12, 1, 12
        self.values = torch.from_numpy(x).to(device)
        # 原始增益均为 1000/mV，逐导联标准化时增益抵消。只在训练折上拟合。
        train = self.values[: counts[0]]
        sums = torch.zeros(2, 12, dtype=torch.float64, device=device)
        for part in train.split(131072):
            sums[0] += part.double().sum(0)
            sums[1] += part.double().square().sum(0)
        self.mean = (sums[0] / len(train)).float()
        self.std = (sums[1] / len(train) - (sums[0] / len(train)) ** 2).sqrt().float()
        self.train, self.val, self.test = torch.arange(len(x), device=device).split(counts.tolist())

    def get(self, idx):
        return (self.values[idx].float() - self.mean) / self.std


def load_archive(root, name, group, device):
    root = Path(root)
    if name in ('camel', 'camel_flow', 'large'):
        return Stations(root, name, device)
    if name == 'ptbxl':
        return ECG(root / 'raw' / 'ptbxl.zip', device)
    return Series(name, device, root / 'data', window=1 if group == 'single' else 24)
