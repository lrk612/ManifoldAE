"""用训练帧的近邻 MLE 估计数据本征维度，保留去噪器的预测噪声谱作对照。"""

import matplotlib.pyplot as plt
import numpy as np
import torch


def pooled_mle(train, k_min=10, k_max=20, block_size=256):
    """每个 k 先合并所有点的对数距离比，再计算该 k 的估计值。"""
    x = np.unique(np.asarray(train, dtype=np.float64), axis=0)
    if not 2 <= k_min <= k_max < len(x):
        raise ValueError('Need 2 <= k_min <= k_max < number of distinct training frames.')
    norm = np.einsum('ij,ij->i', x, x)
    k = np.arange(k_min, k_max + 1)
    total = np.zeros(len(k))
    # 分块精确搜索。仅排除自身，保留时间近邻。
    for start in range(0, len(x), block_size):
        rows = slice(start, start + block_size)
        dist = x[rows] @ x.T
        dist *= -2
        dist += norm[None, :]
        dist += norm[rows, None]
        np.fill_diagonal(dist[:, start:], np.inf)
        dist.partition(k_max - 1, axis=1)
        nearest = np.sort(dist[:, :k_max], axis=1)
        if np.any(nearest[:, 0] <= 0):
            raise ValueError('Nonpositive neighbor distance after deduplication.')
        log_r = .5 * np.log(nearest)  # dist 存储平方欧氏距离。
        total += ((k - 1) * log_r[:, k - 1] - log_r.cumsum(1)[:, k - 2]).sum(0)
    if np.any(total <= 0):
        raise ValueError('MLE is undefined for tied distances at all anchors.')
    return len(x) * (k - 1) / total


@torch.no_grad()
def spectra(model, train, anchors=31):
    """每个锚点单独测量；第一个锚点与流形实验的 id_spectrum 取法相同。"""
    width = train.shape[1]
    device = next(model.parameters()).device
    rng = torch.Generator().manual_seed(1)
    values = []
    for _ in range(anchors):
        x = train[torch.randint(len(train), (1,), generator=rng)].to(device)
        noise = torch.randn(4 * width, width, generator=rng).to(device)
        t = noise.new_full((len(noise), 1), .99)
        noisy = t * x + (1 - t) * noise
        predicted = (noisy - t * model(noisy, t)) / (1 - t)
        centered = predicted - predicted.mean(0)
        values.append(torch.linalg.svdvals(centered.cpu()).numpy())
    return np.stack(values)


def dimensions(values, max_dim=None):
    # 最大相邻落差前的主方向对应法空间，余下的方向对应切空间。
    if max_dim is not None:
        # 在末尾 max_dim + 1 个奇异值上找落差，等价于限制候选 d <= max_dim。
        values = values[:, -(max_dim + 1):]
    normal = (values[:, :-1] - values[:, 1:]).argmax(axis=1) + 1
    return values.shape[1] - normal


def tail_bends(values, span=32):
    """用连续的两段直线定位谱尾整段下降的起点，仅作对照。"""
    if values.shape[1] < span:
        return None
    # 从最小奇异值往回数，前段陡、后段缓。每个锚点独立拟合。
    x = np.arange(span)
    y = values[:, -span:][:, ::-1].T
    errors = []
    for d in range(2, span - 1):
        design = np.column_stack([np.ones(span), x, np.maximum(x - d + .5, 0)])
        coef, residual, *_ = np.linalg.lstsq(design, y, rcond=None)
        errors.append(np.where(coef[-1] < 0, residual, np.inf))
    errors = np.stack(errors)
    return np.where(np.isfinite(errors.min(0)), errors.argmin(0) + 2, np.nan)


def plot_spectrum(model, train, folder):
    values = spectra(model, train)
    raw = dimensions(values)
    # 在 h 的宽度范围内另算一次谱隙，仅作诊断。
    dims = dimensions(values, max_dim=model.encoder[-1].out_features)
    width = train.shape[1]
    d = int(np.median(dims))
    print(f'DIM first={raw[0]} median={int(np.median(raw))} anchors={raw.tolist()}', flush=True)
    print(f'SPECTRUM gap={d} constrained={dims.tolist()}', flush=True)
    bends = tail_bends(values)
    fig, (ax, tail, hist) = plt.subplots(1, 3, figsize=(13, 3.6), layout='constrained')
    ax.plot(np.arange(1, width + 1), values.T, color='steelblue', alpha=.2)
    ax.plot(np.arange(1, width + 1), np.median(values, 0), color='navy', label='Median spectrum')
    ax.axvline(width - np.median(raw) + .5, ls='--', color='coral', label='Median gap location')
    ax.set(xlabel='Component', ylabel='Predicted-noise singular value',
           title=f'Full spectrum, median d = {int(np.median(raw))}')
    ax.legend(frameon=False)
    span = min(width, max(32, d + 5))
    tail.plot(np.arange(width - span + 1, width + 1), values[:, -span:].T,
              color='steelblue', alpha=.25)
    tail.axvline(width - d + .5, ls='--', color='coral', label=f'Single gap: d = {d}')
    if bends is not None and np.isfinite(bends).any():
        bend = np.nanmedian(bends)
        print(f'TAIL median={bend:g} anchors={bends.tolist()}', flush=True)
        tail.axvline(width - bend + .5, ls=':', lw=2, color='teal', label=f'Bend: d = {bend:g}')
    tail.set(xlabel='Component', title='Tail of spectrum')
    tail.legend(frameon=False, fontsize=9)
    levels, counts = np.unique(dims, return_counts=True)
    hist.bar(levels, counts, width=max(.8, np.ptp(levels) * .015))
    hist.set(xlabel='Candidate dimension', ylabel='Anchor count', title=f'Median constrained gap = {d}')
    fig.savefig(folder / 'id_spectrum.png', dpi=180)
    plt.close(fig)


def estimate(train, folder):
    # 展示近邻数的影响，报告 k = 10 到 20 的估计均值。
    k = np.arange(5, 41)
    curve = pooled_mle(train, k[0], k[-1])
    value = curve[(k >= 10) & (k <= 20)].mean()
    d = int(np.floor(value + .5))
    print(f'MLE k=10..20 mean={value:.6f} rounded={d}', flush=True)
    fig, ax = plt.subplots(figsize=(6, 3.5), layout='constrained')
    ax.axvspan(10, 20, alpha=.12, color='steelblue')
    ax.plot(k, curve, color='steelblue')
    ax.axhline(value, ls='--', color='coral', label=f'Mean (k = 10–20) = {value:.2f}')
    ax.set(xlabel='Neighbors k', ylabel='Pooled MLE', title='Training data intrinsic dimension')
    ax.legend(frameon=False)
    fig.savefig(folder / 'id_mle.png', dpi=180)
    plt.close(fig)
    return d


def geometry(ds, folder):
    """MLE 在固定训练子样本上估计。扩散切换时间和 PCA 使用全部训练窗口。"""
    n = len(ds.train)
    ranks = np.random.default_rng(1).choice(n, min(n, 8192), replace=False)
    sample = ds.from_ranks(ds.train, ranks).cpu()
    d = estimate(sample.numpy(), folder)
    d = max(1, min(d, 64, ds.width - 1))
    second = torch.zeros(ds.width, ds.width, device=ds.device, dtype=torch.float64)
    total = second.new_zeros(ds.width)
    count = 0
    for _, x in ds.stream(ds.train, 32768):
        total += x.sum(0, dtype=torch.float64)
        second += (x.T @ x).double()
        count += len(x)
    if count != n:
        raise ValueError('Training stream did not cover all valid samples')
    mean = total / n
    cov = (second - n * mean.outer(mean)) / (n - 1)
    values, axes = torch.linalg.eigh(cov.cpu())
    ts = 1 / (1 + values[-1].sqrt().item())
    return d, ts, mean.float().cpu(), axes[:, -2:].flip(1).float(), sample
