"""下载和读取单帧观测。运行 python -m timeseries.data [系统名]。"""

import argparse
import hashlib
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np


ROOT = Path('data/timeseries')
LSTNET = 'laiguokun/multivariate-time-series-data'
# 固定原文件的 Git blob，并校验下载内容的 SHA-256。
SOURCES = {
    'weather': ('weather.csv', 'SakanaAI/SearchCast', '490cacf73d5129165cbdabe74f99c39763ae8ebf',
                '34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63'),
    'electricity': ('electricity.txt.gz', LSTNET, 'df158a9fff65428ece107200432a72c992d5e4e9',
                    '3c4c069588198c1fcc95cace7bb69c99922129edfd673b7286661dad20badefa'),
    'traffic': ('traffic.txt.gz', LSTNET, '63ddb74bf7602568f36056a0b1a47aa407f0a6fe',
                'c7be5a00519d344a5ec0eabdbfec5ea0c7dd1eed5f9b1a3843a93bb88086a56d'),
}


def download(name, root=ROOT):
    filename, repo, blob, expected = SOURCES[name]
    path = Path(root) / filename
    if path.exists():
        content = path.read_bytes()
    else:
        request = Request(f'https://api.github.com/repos/{repo}/git/blobs/{blob}',
                          headers={'Accept': 'application/vnd.github.raw+json'})
        with urlopen(request, timeout=120) as response:
            content = response.read()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f'Checksum mismatch for {path}')
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as file:
            file.write(content)
    return path


def load_data(name, root=ROOT, *, return_times=False):
    """按原始行号划分，仅用训练集标准化。可一并返回测试段采样序号。"""
    path = Path(root) / SOURCES[name][0]
    if not path.is_file():
        raise FileNotFoundError(f'Run python -m timeseries.data {name} first')
    if name == 'weather':
        # 第一列为时间戳，重复记录保留第一帧。-9999 是缺测标记。
        options = dict(delimiter=',', skiprows=1, encoding='latin1')
        dates = np.loadtxt(path, usecols=0, dtype='datetime64[m]', **options)
        x = np.loadtxt(path, usecols=range(1, 22), **options)
        keep = (x != -9999).all(axis=1)
        keep[1:] &= dates[1:] != dates[:-1]
        ticks = (dates - dates[0]) // np.timedelta64(10, 'm')
    else:
        x = np.loadtxt(path, delimiter=',')
        ticks = np.arange(len(x))
        # 所有道路同时为零的帧按缺测处理，单通道零值保留。
        keep = (x != 0).any(axis=1) if name == 'traffic' else np.ones(len(x), dtype=bool)
    keep &= np.isfinite(x).all(axis=1)

    n = len(x)
    bounds = (0, int(.7 * n), n - int(.2 * n), n)
    splits = [x[a:b][keep[a:b]] for a, b in zip(bounds, bounds[1:])]
    mean, std = splits[0].mean(axis=0), splits[0].std(axis=0)
    std[std == 0] = 1
    data = tuple(((frames - mean) / std).astype(np.float32) for frames in splits)
    if return_times:
        start = bounds[2]
        return (*data, ticks[start:][keep[start:]])
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('system', choices=(*SOURCES, 'all'), nargs='?', default='all')
    args = parser.parse_args()
    for system in SOURCES if args.system == 'all' else [args.system]:
        print(download(system), flush=True)
