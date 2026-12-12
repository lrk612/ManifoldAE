"""使用小型本地数据检查时间划分、缺测处理与下载校验。"""

import hashlib
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from timeseries.data import SOURCES, download, load_data


class TimeSeriesDataTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_weather_filters_without_shifting_splits(self):
        dates = np.datetime64('2020-01-01') + np.arange(20) * np.timedelta64(10, 'm')
        dates[14] = dates[13]  # 重复时间戳跨越训练、验证分界。
        x = np.arange(20.)[:, None] + np.arange(21)
        x[2, 7] = -9999
        x[18, 9] = np.nan
        with (self.root / 'weather.csv').open('w') as file:
            print('date', *range(21), sep=',', file=file)
            for date, row in zip(dates, x):
                print(date, *row, sep=',', file=file)

        *splits, ticks = load_data('weather', self.root, return_times=True)
        np.testing.assert_array_equal(ticks, [16, 17, 19])
        train = np.delete(x[:14], 2, axis=0)
        for actual, raw in zip(splits, (train, x[15:16], x[[16, 17, 19]])):
            self.assertEqual(actual.dtype, np.float32)
            np.testing.assert_allclose(actual, (raw - train.mean(0)) / train.std(0), atol=1e-6)

    def test_zero_frames(self):
        x = np.column_stack((np.arange(10.), np.zeros(10)))
        for name in ('electricity', 'traffic'):
            np.savetxt(self.root / SOURCES[name][0], x, delimiter=',')
            train, valid, test = load_data(name, self.root)
            self.assertEqual(len(train), 6 if name == 'traffic' else 7)
            self.assertEqual((len(valid), len(test)), (1, 2))
            np.testing.assert_array_equal(train[:, 1], 0)

    @patch('timeseries.data.urlopen')
    def test_download_checksum_and_reuse(self, urlopen):
        source = ('fixture.csv', 'owner/repo', 'blob', hashlib.sha256(b'data').hexdigest())
        with patch.dict(SOURCES, fixture=source):
            urlopen.return_value = BytesIO(b'invalid')
            with self.assertRaises(ValueError):
                download('fixture', self.root)
            self.assertFalse((self.root / 'fixture.csv').exists())
            urlopen.return_value = BytesIO(b'data')
            path = download('fixture', self.root)
            self.assertEqual(download('fixture', self.root), path)
            path.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                download('fixture', self.root)
            self.assertEqual(path.read_bytes(), b'changed')
            self.assertEqual(urlopen.call_count, 2)


if __name__ == '__main__':
    unittest.main()
