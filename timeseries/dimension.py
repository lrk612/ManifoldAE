"""用小噪声下预测噪声的局部奇异值谱估计本征维度。"""

import matplotlib.pyplot as plt
import numpy as np
import torch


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


def estimate(model, train, folder):
    values = spectra(model, train)
    raw = dimensions(values)
    # h 的宽度限定专家压缩范围。保留全谱原估计，避免把配置值当作真维度。
    dims = dimensions(values, max_dim=model.encoder[-1].out_features)
    width = train.shape[1]
    d = int(np.median(dims))
    print(f'DIM first={raw[0]} median={int(np.median(raw))} anchors={raw.tolist()}', flush=True)
    print(f'CONFIG d={d} constrained={dims.tolist()}', flush=True)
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
    hist.set(xlabel='Candidate dimension', ylabel='Anchor count', title=f'Expert width = {d}')
    fig.savefig(folder / 'id_spectrum.png', dpi=180)
    plt.close(fig)
    return d
