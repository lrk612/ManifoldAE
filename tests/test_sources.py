"""用合成的小文件检查原始数据转换、时标及缓存校验，不访问网络。"""

import gzip
import hashlib
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from timeseries.sources import SHAPES, SOURCES, read_raw


class RawSeriesTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.raw = Path(tmp.name)

    def read_fixture(self, name, filename, shape, content):
        source = ('https://example.invalid/file', hashlib.sha256(content).hexdigest())
        with patch.dict(SOURCES, {filename: source}), patch.dict(SHAPES, {name: shape}):
            return read_raw(name, self.raw)

    @patch('timeseries.sources.urlopen')
    def test_traffic_download_and_cache(self, urlopen):
        data = gzip.compress(b'0,0\n0,2\n3,0\n')

        def read():
            return self.read_fixture('traffic', 'traffic.txt.gz', (3, 2, 1), data)

        path = self.raw / 'traffic.txt.gz'
        urlopen.return_value = BytesIO(b'corrupt')
        with self.assertRaises(ValueError):
            read()
        self.assertFalse(path.exists())

        urlopen.return_value = BytesIO(data)
        x, ids = read()
        np.testing.assert_array_equal(ids, [0, 1])
        self.assertEqual(x.dtype, np.float32)
        np.testing.assert_array_equal(x[:, :, 0], [[np.nan, np.nan], [0, 2], [3, 0]])
        np.testing.assert_array_equal(read()[0], x)
        path.write_bytes(b'corrupt')
        with self.assertRaises(ValueError):
            read()
        self.assertEqual(urlopen.call_count, 2)
        self.assertEqual(path.read_bytes(), b'corrupt')

    def test_weather_keeps_time_slots(self):
        data = (b'date,a,b\n2020-01-01 00:00,1,2\n2020-01-01 00:00,3,4\n'
                b'2020-01-01 00:10,-9999,5\n2020-01-01 00:20,6,7\n')
        (self.raw / 'weather.csv').write_bytes(data)
        x, _ = self.read_fixture('weather', 'weather.csv', (4, 1, 2), data)
        self.assertTrue(np.isnan(x[1:3]).all())
        np.testing.assert_array_equal(x[[0, 3], 0], [[1, 2], [6, 7]])

    def test_london_preserves_node_ids_and_missing_intervals(self):
        path = self.raw / 'london.zip'
        with ZipFile(path, 'w') as f:
            f.writestr('london.tsf', '@data\nT1:2011-11-24 00-00-01:2,?,0\n'
                       'T3:2011-11-24 01-00-00:4,5\n')
        x, ids = self.read_fixture('london', path.name, (4, 2, 1), path.read_bytes())
        np.testing.assert_array_equal(ids, ['T1', 'T3'])
        np.testing.assert_array_equal(x[:, :, 0], [[2, np.nan], [np.nan, np.nan], [0, 4], [np.nan, 5]])


if __name__ == '__main__':
    unittest.main()
