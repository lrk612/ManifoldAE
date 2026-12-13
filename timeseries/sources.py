"""获取并核验原始时间序列。缓存文件名见 SOURCES，也可手动放入 raw 目录。"""

from datetime import datetime
import hashlib
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd


SHAPES = {
    'ausgrid': (52608, 300, 1), 'london': (39696, 5560, 1), 'pedestrian': (96432, 66, 1),
    'solar': (52560, 137, 1), 'traffic': (17544, 862, 1), 'appliances': (19735, 1, 26),
    'etth1': (17420, 1, 7), 'ettm1': (69680, 1, 7), 'weather': (52696, 1, 21),
    'sdwpf': (35280, 134, 10),
}
_AUS = 'https://raw.githubusercontent.com/Pradeep-yatipiya/AusGrid-Solar-Home-Dataset/HEAD/'
_ETT = 'https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/'
_HF = 'https://huggingface.co/datasets/'
_MONASH = _HF + 'Monash-University/monash_tsf/resolve/main/data/'
# 每个下载文件的 SHA-256，同时用于检查手动缓存。
SOURCES = {
    'solar2010.zip': (_AUS + 'Solar%20home%202010-2011.zip',
                      '85046048c5e1457d50dac3c6163f039b56248e8fd8e0f78ab826934062303555'),
    'solar2011.zip': (_AUS + 'Solar%20home%202011-2012.zip',
                      '2fcb79b9da88c7ae1a267e856dd3106619dd2ffd8b7d0a2e375b63f86a8fba3b'),
    'solar2012.zip': (_AUS + 'Solar%20home%202012-2013.zip',
                      '0118bd09ec91281dda5632d702c4a9698c5ce3ca1dca38ee772b4f1da6447145'),
    'london.zip': (_MONASH + 'london_smart_meters_dataset_with_missing_values.zip',
                   '20a0ead3ad2ed7c073a9372062cbd473fdbbcf5d86d73d1c97bd3909a0cf7ac8'),
    'pedestrian.zip': (_MONASH + 'pedestrian_counts_dataset.zip',
                       '6e81cb8cad43650e7e0f754a1103fc75c960e03387bae9b91146aa3241c9aa50'),
    'solar_AL.txt.gz': ('https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/'
                         'master/solar-energy/solar_AL.txt.gz',
                         '1ae9329c3e1032acbb8dd080bfc397c44507006812a715d2788f172820489a1c'),
    'traffic.txt.gz': ('https://api.github.com/repos/laiguokun/multivariate-time-series-data/'
                       'git/blobs/63ddb74bf7602568f36056a0b1a47aa407f0a6fe',
                       'c7be5a00519d344a5ec0eabdbfec5ea0c7dd1eed5f9b1a3843a93bb88086a56d'),
    'appliances.zip': ('https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip',
                       '2fccf354445d886e7917620b0195db1f3e3e34d5a067a93b844694a4c561255a'),
    'etth1.csv': (_ETT + 'ETTh1.csv',
                  'f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066'),
    'ETTm1.csv': (_ETT + 'ETTm1.csv',
                  '6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e'),
    'weather.csv': ('https://api.github.com/repos/SakanaAI/SearchCast/git/blobs/'
                    '490cacf73d5129165cbdabe74f99c39763ae8ebf',
                    '34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63'),
    'wind-mirror.csv': (_HF + 'private-r/wind-kdd-cup-2022/resolve/main/wind-kdd-cup-2022/'
                        '85b5cb4eea5a4f259766f42a448e2c04a7499c43e1ae4cc28fbdee8e087e2385'
                        '%3FresponseContentDisposition%3Dattachment%3B%20filename%3Dwtbdata_245days.csv',
                        '6cf7613a82c61bb5cf9fcbbf22e3f6c48165fa32021eb6f1905cb2b7af4d7667'),
}


def _check(path, expected):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f'Checksum mismatch for {path}')


def _fetch(raw, filename):
    url, expected = SOURCES[filename]
    path = raw / filename
    if path.is_file():
        _check(path, expected)
        return path
    raw.mkdir(parents=True, exist_ok=True)
    urls = [url]
    if url.startswith(_HF):
        urls.append(url.replace('huggingface.co', 'hf-mirror.com'))
    for address in urls:
        headers = {'Accept': 'application/vnd.github.raw+json'} if 'api.github.com/' in address else {}
        with NamedTemporaryFile(dir=raw, delete=False) as tmp:
            pending = Path(tmp.name)
        try:
            with urlopen(Request(address, headers=headers), timeout=120) as src, pending.open('wb') as dst:
                copyfileobj(src, dst, 1024 * 1024)
            _check(pending, expected)
            pending.replace(path)
            return path
        except OSError as exc:
            if address == urls[-1]:
                raise OSError(f'Download failed. Cache {url} manually at {path}') from exc
        finally:
            pending.unlink(missing_ok=True)


def _ausgrid(raw):
    # GG 为光伏发电量。00:30 表示第一个半小时结束。
    days = pd.date_range('2010-07-01', '2013-06-30', freq='D')
    x = np.full((len(days), 48, 300), np.nan, dtype=np.float32)
    for year in range(2010, 2013):
        path = _fetch(raw, f'solar{year}.zip')
        df = pd.read_csv(path, skiprows=1, usecols=range(53), encoding='latin1')
        df = df[df['Consumption Category'] == 'GG']
        pattern = '%d-%b-%y' if year == 2010 else '%d/%m/%Y'
        day = days.get_indexer(pd.to_datetime(df.date, format=pattern))
        customer = df.Customer.to_numpy(dtype=int) - 1
        if (day < 0).any() or len(np.unique(300 * day + customer)) != len(day):
            raise ValueError(f'Invalid or repeated customer date in {path}')
        x[day, :, customer] = df.iloc[:, 5:53].to_numpy(dtype=np.float32)
    return x.reshape(-1, 300, 1)


def _monash(path, shape, start, minutes):
    # 每个节点使用自己的起始时间。未启用和缺测时段都保留 NaN。
    length, nodes, _ = shape
    origin = datetime.fromisoformat(start)
    x = np.full((nodes, length), np.nan, dtype=np.float32)
    ids = []
    with ZipFile(path) as archive, archive.open(archive.namelist()[0]) as f:
        for line in f:
            if line.strip() == b'@data':
                break
        for j, line in enumerate(f):
            node, stamp, values = line.strip().split(b':')
            t = datetime.strptime(stamp.decode(), '%Y-%m-%d %H-%M-%S')
            # TSF 里的 00:00:01 对齐至同一分钟。
            seconds = int((t.replace(second=0) - origin).total_seconds())
            offset, residual = divmod(seconds, 60 * minutes)
            y = np.fromstring(values.replace(b'?', b'nan'), sep=',', dtype=np.float32)
            if t.second > 1 or residual or offset < 0 or offset + len(y) > length:
                raise ValueError(f'Invalid time axis for {node} in {path}')
            if len(y) != values.count(b',') + 1 or np.isnan(y).sum() != values.count(b'?'):
                raise ValueError(f'Invalid series for {node} in {path}')
            x[j, offset:offset + len(y)] = y
            ids.append(node.decode())
    if len(set(ids)) != nodes:
        raise ValueError(f'Unexpected node IDs in {path}')
    return np.ascontiguousarray(x.T[:, :, None]), np.asarray(ids)


def _single(path, name):
    frame = pd.read_csv(path, encoding='latin1')
    time = pd.to_datetime(frame.pop('date'))
    if name == 'appliances':
        frame = frame.drop(columns=['rv1', 'rv2'])  # UCI 附加的随机变量
    if name != 'weather':
        step = {'etth1': 60, 'ettm1': 15, 'appliances': 10}[name]
        if not time.diff().iloc[1:].eq(pd.Timedelta(minutes=step)).all():
            raise ValueError(f'Unexpected sampling interval in {path}')
    x = frame.to_numpy(dtype=np.float32)[:, None, :]
    if name == 'weather':
        x[(x == -9999).any((1, 2)) | time.duplicated().to_numpy()] = np.nan
    return x


def _sdwpf(path):
    fields = ['Wspd', 'Wdir', 'Etmp', 'Itmp', 'Ndir', 'Pab1', 'Pab2', 'Pab3', 'Prtv', 'Patv']
    df = pd.read_csv(path, dtype={**dict.fromkeys(fields, 'float32'), 'Tmstamp': 'category'})
    slots = {f'{i//6:02d}:{i%6*10:02d}': i for i in range(144)}
    tick = (df.Day.to_numpy() - 1) * 144 + df.Tmstamp.map(slots).to_numpy(dtype=int)
    index = (df.TurbID.to_numpy() - 1) * 35280 + tick
    if not np.array_equal(index, np.arange(134 * 35280)):
        raise ValueError(f'Unexpected turbine or timestamp order in {path}')
    # KDD Cup 2022 异常标记，另屏蔽环境或机舱温度越界的整帧。
    bad = (((df.Patv <= 0) & (df.Wspd > 2.5)) | (df.Pab1 > 89) | (df.Pab2 > 89)
           | (df.Pab3 > 89) | (df.Ndir.abs() > 720) | (df.Wdir.abs() > 180)
           | ~df.Etmp.between(-80, 100) | ~df.Itmp.between(-80, 100))
    x = df[fields].to_numpy(copy=True)
    x[bad.to_numpy()] = np.nan
    return x.reshape(134, 35280, 10).transpose(1, 0, 2)


def read_raw(name, raw: Path):
    """返回未经节点筛选的 (时刻, 节点, 变量) 数组及原始节点编号。"""
    raw = Path(raw)
    shape = SHAPES[name]
    ids = np.arange(shape[1])
    if name == 'ausgrid':
        x = _ausgrid(raw)
    elif name in ('london', 'pedestrian'):
        start, minutes = ('2011-11-24', 30) if name == 'london' else ('2009-05-01', 60)
        x, ids = _monash(_fetch(raw, name + '.zip'), shape, start, minutes)
    elif name in ('solar', 'traffic'):
        path = _fetch(raw, 'solar_AL.txt.gz' if name == 'solar' else 'traffic.txt.gz')
        x = np.loadtxt(path, delimiter=',', dtype=np.float32)[:, :, None]
        if name == 'traffic':
            x[(x == 0).all(axis=(1, 2))] = np.nan
    elif name == 'sdwpf':
        x = _sdwpf(_fetch(raw, 'wind-mirror.csv'))
        ids += 1
    else:
        filename = {'weather': 'weather.csv', 'appliances': 'appliances.zip',
                    'etth1': 'etth1.csv', 'ettm1': 'ETTm1.csv'}[name]
        x = _single(_fetch(raw, filename), name)
    if x.shape != shape:
        raise ValueError(f'Unexpected {name} shape {x.shape}, expected {shape}')
    return np.ascontiguousarray(x), ids
