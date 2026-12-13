"""CAMELSH v2。按站保存原始 UTC 小时索引和 12 个变量，仅用流量筛选站点。"""

import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
from zipfile import ZipFile
import zlib

import numpy as np

URL = 'https://zenodo.org/records/15066778'
CHECKSUMS = {'timeseries.7z': '68faf47c89cb96c513e89343f87f3f0e',
             'info.csv': 'cb5872491b17c077a27fa24dc9aaac98'}
COLUMNS = ('Streamflow', 'Tair', 'Qair', 'PSurf', 'Wind_E', 'Wind_N', 'LWdown',
           'CRainf_frac', 'CAPE', 'PotEvap', 'Rainf', 'SWdown')
HOURS, STATIONS = 394488, 3166


def _records(raw):
    for name, checksum in CHECKSUMS.items():
        path = raw / name
        if not path.is_file():
            raise FileNotFoundError(f'Download timeseries.7z and info.csv from {URL} to {raw}')
        digest = hashlib.md5()
        with path.open('rb') as f:
            for chunk in iter(lambda: f.read(2**24), b''):
                digest.update(chunk)
        if digest.hexdigest() != checksum:
            raise ValueError(f'Checksum mismatch for {path}')
    with (raw / 'info.csv').open() as f:
        rows = csv.reader(f)
        next(rows)
        return {r[0]: int(r[1]) for r in rows if int(r[1]) > 0}


def _station(data, count):
    from netCDF4 import Dataset

    with Dataset('station.nc', memory=data) as ds:
        ds.set_auto_mask(False)
        clock = ds['DateTime']
        if not clock.units.startswith('hours since 1980-01-01') or not np.array_equal(
                clock[:], np.arange(HOURS)):
            raise ValueError('Unexpected CAMELSH time axis')
        mask = np.isfinite(ds['Streamflow'][:])
        ticks = np.flatnonzero(mask).astype('i4')
        if len(ticks) != count:
            raise ValueError('Streamflow record count differs from info.csv')
        x = np.empty((count, len(COLUMNS)), dtype='f', order='F')
        for j, name in enumerate(COLUMNS):
            x[:, j] = ds[name][:][mask]
    return ticks, x


def _convert(raw, folder):
    expected = _records(raw)
    seven = shutil.which('7z') or shutil.which('7zz')
    if not seven:
        raise RuntimeError('Install 7-Zip (7z or 7zz) to extract CAMELSH.')
    # 固实压缩包顺序解码，内存中每次只保留一个 NetCDF。
    archive = str(raw / 'timeseries.7z')
    listing = subprocess.check_output([seven, 'l', '-slt', archive], text=True)
    entries = [dict(line.split(' = ', 1) for line in part.splitlines() if ' = ' in line)
               for part in listing.split('\n\n')]
    files = [r for r in entries if r.get('Path', '').endswith('.nc')]
    if len(files) != STATIONS or {Path(r['Path']).stem for r in files} != set(expected):
        raise ValueError('Station IDs differ from info.csv')
    with subprocess.Popen([seven, 'e', '-so', archive], stdout=subprocess.PIPE) as proc:
        for rec in files:
            site = Path(rec['Path']).stem
            data = proc.stdout.read(int(rec['Size']))
            if zlib.crc32(data) != int(rec['CRC'], 16):
                raise ValueError(f'Bad NetCDF checksum for {site}')
            ticks, x = _station(data, expected[site])
            out = folder / f'{site}.npz'
            pending = out.with_suffix('.part')
            with pending.open('wb') as f:
                np.savez_compressed(f, ticks=ticks, x=x)
            pending.replace(out)
        if proc.stdout.read(1) or proc.wait():
            raise RuntimeError('CAMELSH extraction failed')


def _flow_profile(path):
    # x 按列存放，读完流量即可停止解压。划分边界按原始时钟定位。
    with ZipFile(path) as z:
        with z.open('ticks.npy') as f:
            t = np.load(f)
        with z.open('x.npy') as f:
            if np.lib.format.read_magic(f) != (1, 0):
                raise ValueError(f'Unexpected NPY format in {path}')
            shape, columns, dtype = np.lib.format.read_array_header_1_0(f)
            if shape != (len(t), len(COLUMNS)) or dtype != np.float32:
                raise ValueError(f'Unexpected observations in {path}')
            if columns:
                q = np.frombuffer(f.read(len(t)*dtype.itemsize), dtype=dtype, count=len(t))
            else:
                q = np.frombuffer(f.read(), dtype=dtype).reshape(shape)[:, 0]
    i, j = t.searchsorted([int(.7*HOURS), HOURS-int(.2*HOURS)])
    std = q[i:j].std(dtype='d') if j-i >= 24 else np.nan
    if i < 24 or not np.any(t[23:i] - t[:i-23] == 23):
        return np.nan, np.nan, np.nan, std
    train = q[:i].astype('d')
    return train.std(), *np.quantile(train, [.01, .99]), std


def flow_statistics(folder):
    """按文件名排序，返回训练段标准差、P01、P99 以及单独的验证段标准差。"""
    files = sorted(Path(folder).glob('*.npz'))
    if len(files) != STATIONS:
        raise ValueError(f'Expected {STATIONS} stations in {folder}')
    with ThreadPoolExecutor(4) as pool:
        values = np.asarray(list(pool.map(_flow_profile, files)))
    return values[:, None, :3], values[:, 3:]


def prepare(root=Path('data/timeseries')):
    from .filtering import select_sites

    folder = Path(root) / 'camel'
    folder.mkdir(parents=True, exist_ok=True)
    if len(list(folder.glob('*.npz'))) < STATIONS:
        _convert(Path(root) / 'raw', folder)
    keep, reasons = select_sites('camel', *flow_statistics(folder))
    np.save(folder / 'sites.npy', keep)
    return keep, reasons


if __name__ == '__main__':
    sites, _ = prepare()
    print('CAMELSH', len(sites), '/', STATIONS)
