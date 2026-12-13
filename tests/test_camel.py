"""用内存中的单站数据检查 CAMELSH 流量统计和时钟边界。"""

import hashlib
from io import BytesIO
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from timeseries import camel
from timeseries.camel import COLUMNS, HOURS, _flow_profile

SEVEN = shutil.which('7z') or shutil.which('7zz')


def site(ticks, flow, order='F'):
    data = BytesIO()
    x = np.full((len(ticks), 12), np.nan, dtype='f', order=order)
    x[:, 0] = flow
    np.savez_compressed(data, ticks=ticks, x=x)
    data.seek(0)
    return data


class CamelTests(unittest.TestCase):
    @unittest.skipUnless(SEVEN, 'Requires 7-Zip')
    def test_archive_to_selected_stations(self):
        from netCDF4 import Dataset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / 'raw'
            raw.mkdir()
            (raw / 'info.csv').write_text('site,count\n001,99\n002,12\n003,0\n')
            for name, count in [('001', 99), ('002', 12)]:
                with Dataset(raw / f'{name}.nc', 'w') as ds:
                    ds.createDimension('time', 100)
                    clock = ds.createVariable('DateTime', 'i4', ('time',))
                    clock.units = 'hours since 1980-01-01'
                    clock[:] = np.arange(100)
                    for j, column in enumerate(COLUMNS):
                        y = ds.createVariable(column, 'f4', ('time',))
                        y[:] = np.arange(100) + j
                        y[count:] = np.nan
            subprocess.run([SEVEN, 'a', 'timeseries.7z', '001.nc', '002.nc'],
                           cwd=raw, stdout=subprocess.DEVNULL, check=True)
            hashes = {key: hashlib.md5((raw / key).read_bytes()).hexdigest()
                      for key in camel.CHECKSUMS}
            with patch.multiple(camel, HOURS=100, STATIONS=2, CHECKSUMS=hashes):
                keep, reasons = camel.prepare(root)
            np.testing.assert_array_equal(keep, [0])
            self.assertEqual(reasons[1], 'no_train_window')
            with np.load(root / 'camel' / '001.npz') as station:
                np.testing.assert_array_equal(station['ticks'], np.arange(99))
                np.testing.assert_array_equal(station['x'], np.arange(99)[:, None] + np.arange(12))

    def test_only_flow_with_original_clock(self):
        a, b = int(.7 * HOURS), HOURS - int(.2 * HOURS)
        ticks = np.r_[np.arange(a-24, a), np.arange(a, a+24), b]
        train = np.arange(24.)
        flow = np.r_[train, train*2, 1e8]
        expected = [train.std(), *np.quantile(train, [.01, .99]), 2*train.std()]
        for order in ('F', 'C'):
            np.testing.assert_allclose(_flow_profile(site(ticks, flow, order)), expected)

    def test_gap_and_short_validation(self):
        a = int(.7 * HOURS)
        ticks = np.r_[np.arange(12), np.arange(13, 25), np.arange(a, a+23)]
        result = _flow_profile(site(ticks, np.arange(len(ticks))))
        self.assertTrue(np.isnan(result).all())
