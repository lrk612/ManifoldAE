"""筛选单位为整站。同一物理量仅在本数据集的不同站点间比较。"""

import numpy as np


def select_sites(name, profiles, validation_std):
    """profiles 的末轴是训练标准差、P01、P99。无连续训练窗口的站点为 NaN。"""
    sd, p01, p99 = np.moveaxis(profiles, 2, 0)
    valid = np.isfinite(sd).all(1)
    if not valid.any():
        raise ValueError(f'{name} has no valid training windows')
    reasons = np.full(len(sd), '', dtype='<U32')
    reasons[~valid] = 'no_train_window'
    # 仅在逐站诊断发现异常集中的四组启用额外筛选。
    if name in ('london', 'traffic', 'sdwpf', 'camel'):
        median = np.median(sd[valid], axis=0)
        low = sd < .1 * median
        # 对数尺度的中位数和 MAD，避免少数极小分母放大标准化后的噪声。
        log_sd = np.log(np.where(sd > 0, sd, np.nan))
        center = np.nanmedian(log_sd, axis=0)
        mad = np.nanmedian(abs(log_sd - center), axis=0)
        tiny = (sd > 0) & (sd < .01 * median) & (log_sd < center - 3.5 * 1.4826 * mad)
        jump = (sd > 0) & (validation_std > 4 * sd)
        reasons[valid & jump.any(1)] = 'scale_change'
        reasons[valid & tiny.any(1)] = 'extreme_scale'
        reasons[valid & (low & (p01 == p99)).any(1)] = 'near_constant'
        reasons[valid & (low.sum(1) >= 2)] = 'multiple_low_scales'
    return np.flatnonzero(reasons == ''), reasons


def screen(name, x, window):
    """先确定时间分界，再逐站统计。筛选过程不使用测试段数据。"""
    n, nodes, channels = x.shape
    a, b = int(.7 * n), n - int(.2 * n)
    stats = np.full((nodes, channels, 3), np.nan)
    val_std = np.full((nodes, channels), np.nan)
    for j in range(nodes):
        train = x[:a, j]
        t = np.flatnonzero(np.isfinite(train).all(1))
        if len(t) < window or not np.any(t[window-1:] - t[:len(t)-window+1] == window-1):
            continue
        y = train[t].astype(np.float64)
        stats[j, :, 0] = y.std(0)
        stats[j, :, 1:] = np.quantile(y, [.01, .99], axis=0).T
        val = x[a:b, j]
        val = val[np.isfinite(val).all(1)]
        if len(val) >= window:
            val_std[j] = val.std(0, dtype=np.float64)
    return select_sites(name, stats, val_std)
