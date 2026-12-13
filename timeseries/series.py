"""时间轴始终保留缺测位置，窗口按当前帧、前一帧、再前一帧的顺序排列。"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .camel import COLUMNS, HOURS, STATIONS
from .data import GROUP, ROOT
from .train import PHASE1_EPOCHS, STEPS


def boundaries(n):
    return (0, int(.7 * n), n - int(.2 * n), n)


class Series:
    """常规数据只保存原始帧和合法终点，按批次展开窗口。"""

    def __init__(self, name, device, root=ROOT, *, window=None):
        self.name, self.device = name, torch.device(device)
        self.M = window if window is not None else (1 if GROUP[name] == 'single' else 24)
        with np.load(Path(root) / f'{name}.npz') as f:
            x = f['x']
            self.ids = f['nodes'] if 'nodes' in f else np.arange(x.shape[1])
            if window is not None:
                x = x.astype(np.float32, copy=False)
                if 'ticks' in f and np.any(np.diff(f['ticks']) != 1):
                    raise ValueError('Preserve missing ticks as NaN frames before building windows.')
        self.T, self.N, self.C = x.shape
        self.width = self.M * self.C
        cuts = boundaries(self.T)
        valid = np.isfinite(x).all(-1)
        train = np.where(valid[:cuts[1], :, None], x[:cuts[1]], np.nan)
        if window is not None:
            unused = valid[:cuts[1]].sum(0) < self.M
            valid[:, unused] = False
            train[:, unused] = 0.
        mean = np.nanmean(train, axis=0, dtype=np.float64)
        std = np.nanstd(train, axis=0, dtype=np.float64)
        std[std < 1e-10] = 1.
        values = ((x - mean) / std).astype(np.float32)
        self.values = torch.from_numpy(values.transpose(1, 0, 2).copy()).to(device).flatten(0, 1)
        self.offset = torch.arange(self.M, device=device)

        # 缺测前缀和相等表示整个窗口有效。每个划分单独枚举，不跨边界。
        missing = np.pad(np.cumsum(~valid.T, axis=1, dtype=np.int32), ((0, 0), (1, 0)))
        splits = []
        for a, b in zip(cuts, cuts[1:]):
            if b - a < self.M:
                splits.append(torch.empty(0, device=device, dtype=torch.long))
                continue
            good = missing[:, a+self.M:b+1] == missing[:, a:b+1-self.M]
            node, start = np.nonzero(good)
            splits.append(torch.from_numpy(node*self.T + a + start + self.M - 1).to(device))
        self.train, self.val, self.test = splits

    def get(self, idx):
        if self.M == 1:
            return self.values[idx]
        return self.values[idx[:, None] - self.offset].flatten(1)

    def from_ranks(self, part, ranks):
        return self.get(part[torch.as_tensor(ranks, dtype=torch.long, device=self.device)])

    def stream(self, part, size):
        for idx in part.split(size):
            yield idx // self.T, self.get(idx)

    def batches(self, size, seed):
        # 每次打乱整池，保留不足一批的尾部。大数据集分块处理随机索引。
        tail = self.train[:0]
        n = len(self.train)
        dtype = torch.int32 if n > 50_000_000 else torch.long
        while True:
            order = torch.randperm(n, device=self.device, dtype=dtype)
            for ids in order.split(65536):
                idx = torch.cat([tail, self.train[ids.long()]])
                stop = len(idx) // size * size
                for j in range(0, stop, size):
                    yield self.get(idx[j:j+size])
                tail = idx[stop:].clone()

    def first_trace(self):
        node = int(self.test[0]) // self.T
        ids = self.test[self.test // self.T == node]
        cut = np.r_[0, 1 + np.flatnonzero(np.diff(ids.cpu().numpy()) != 1), len(ids)]
        i = np.diff(cut).argmax()
        idx = ids[cut[i]:min(cut[i+1], cut[i]+4096)]
        return node, int(idx[0]) % self.T, self.get(idx)


class Segments:
    """CAMELSH 用连续区间代替数亿个逐窗索引。"""

    def __init__(self):
        self.sites = []

    def add(self, node, ticks, offset, window):
        edges = np.r_[0, 1 + np.flatnonzero(np.diff(ticks) != 1), len(ticks)]
        length = np.diff(edges) - window + 1
        ok = length > 0
        if ok.any():
            starts = edges[:-1][ok] + window - 1
            self.sites.append((node, offset + starts, length[ok]))

    def finish(self):
        start = np.concatenate([s for _, s, _ in self.sites])
        self.stop = np.concatenate([n for _, _, n in self.sites]).cumsum(dtype=np.int64)
        self.shift = start - np.r_[0, self.stop[:-1]]

    def __len__(self):
        return int(self.stop[-1])

    def positions(self, ranks):
        return ranks + self.shift[self.stop.searchsorted(ranks, side='right')]


def read_station(path):
    with np.load(path) as f:
        ticks, x = f['ticks'], np.ascontiguousarray(f['x'])
    ok = np.isfinite(x).all(1)
    if not ok.all():
        ticks, x = ticks[ok], x[ok]
    if len(ticks) == 0 or ticks[0] < 0 or ticks[-1] >= HOURS or (np.diff(ticks) <= 0).any():
        raise ValueError(f'Invalid timestamps in {path}')
    i, j = ticks.searchsorted(boundaries(HOURS)[1:3])
    if i < 24:
        raise ValueError(f'No training history in {path}')
    train = x[:i].astype(np.float64)
    std = train.std(0)
    std[std < 1e-10] = 1.
    return ticks, ((x - train.mean(0)) / std).astype('f'), (0, i, j, len(x))


class BasinSeries:
    """所有有效站点观测留在主存，只将当前批次传到设备。"""

    def __init__(self, device, root=ROOT):
        self.name, self.device = 'camel', torch.device(device)
        self.T, self.M, self.C = HOURS, 24, len(COLUMNS)
        self.width = self.M * self.C
        folder = Path(root) / self.name
        files = sorted(folder.glob('*.npz'))
        sites = np.load(folder / 'sites.npy')
        if (len(files) != STATIONS or not len(sites) or sites[0] < 0 or sites[-1] >= STATIONS
                or (np.diff(sites) <= 0).any()):
            raise ValueError('Invalid CAMELSH station index')
        paths = [files[i] for i in sites]
        self.ids = [p.stem for p in paths]
        self.N = len(sites)
        self.train, self.val, self.test = parts = [Segments() for _ in range(3)]
        self.values = np.empty((self.N * HOURS, self.C), np.float32)
        self.offset = torch.arange(self.M, device=device)
        count = 0
        with ThreadPoolExecutor(6) as pool:
            for first in range(0, self.N, 16):
                for node, row in enumerate(pool.map(read_station, paths[first:first+16]), first):
                    ticks, x, cuts = row
                    self.values[count:count+len(x)] = x
                    for part, l, r in zip(parts, cuts, cuts[1:]):
                        part.add(node, ticks[l:r], count + l, self.M)
                    if len(self.test.sites) == 1 and self.test.sites[0][0] == node:
                        _, starts, lengths = self.test.sites[0]
                        i = lengths.argmax()
                        pos = starts[i]
                        self.trace = node, int(ticks[pos-count]), pos, min(lengths[i], 4096)
                    count += len(x)
                if first % 512 == 0:
                    print('READ', self.name, first, self.N, flush=True)
        self.values = self.values[:count]
        for part in parts:
            part.finish()

    def get(self, pos):
        windows = np.lib.stride_tricks.sliding_window_view(self.values, self.M, axis=0)
        batch = windows.transpose(0, 2, 1)[:, ::-1, :][pos-self.M+1].reshape(-1, self.width)
        return torch.from_numpy(np.ascontiguousarray(batch)).to(self.device)

    def from_ranks(self, part, ranks):
        return self.get(part.positions(np.asarray(ranks, np.int64)))

    def batches(self, size, seed):
        # 每次只生成一个训练周期所需的随机下标，避免对整池窗口排序。
        count = min(PHASE1_EPOCHS * STEPS * size, len(self.train) // size * size)
        while True:
            rng = np.random.default_rng(seed)
            ids = np.empty(0, dtype=np.int64)
            while len(ids) < count:
                more = int(1.15 * (count - len(ids))) + 1024
                ids = np.unique(np.r_[ids, rng.integers(len(self.train), size=more)])
            rng.shuffle(ids)
            ids = ids[:count]
            for start in range(0, count, 16384):
                yield from self.from_ranks(self.train, ids[start:start+16384]).split(size)
            seed += 1

    def stream(self, part, size):
        for node, starts, lengths in part.sites:
            left = starts[0] - self.M + 1
            right = starts[-1] + lengths[-1]
            raw = torch.from_numpy(self.values[left:right]).to(self.device)
            shift = starts - left - np.r_[0, lengths.cumsum()[:-1]]
            ends = np.arange(lengths.sum()) + np.repeat(shift, lengths)
            for idx in torch.from_numpy(ends).to(self.device).split(size):
                yield node, raw[idx[:, None] - self.offset].reshape(-1, self.width)

    def first_trace(self):
        node, start, pos, length = self.trace
        return node, start, self.get(pos + np.arange(length))


def load_data(name, device, root=ROOT):
    if name == 'camel':
        return BasinSeries(device, root)
    return Series(name, device, root)
