"""固定加噪路径与实际 Euler 路径上的专家切换统计。"""

import numpy as np
import torch


@torch.no_grad()
def fixed_routes(model, truth, ts):
    """每列固定一对观测和噪声，只改变扩散时间。"""
    device = next(model.parameters()).device
    # Cylinder 只有 100 个参考场，不重复取样。
    ranks = torch.linspace(0, len(truth) - 1, min(192, len(truth)), device=truth.device).long()
    points = truth[ranks].to(device)
    rng = torch.Generator(device=device).manual_seed(20261213)
    eps = torch.randn(64, points.shape[1], generator=rng, device=device, dtype=points.dtype)
    grid = np.linspace(ts, 1, 33, endpoint=False) + (1 - ts) / 66
    # 二维场每次只构造 2 × 64 个加噪输入，避免一次展开所有组合。
    batch = 2 if hasattr(model.autoencoder, 'field_shape') else len(points)
    labels = []
    for t in grid.clip(.01, .99):
        row = []
        for x in points.split(batch):
            xt = (t * x[:, None] + (1 - t) * eps[None]).flatten(0, 1)
            h = model.autoencoder.encode(xt, xt.new_full((len(xt), 1), t))
            row.append(model.moe.gate(h).softmax(-1).argmax(-1))
        labels.append(torch.cat(row))
    return torch.stack(labels).cpu().numpy()


def consistency(routes):
    """输入为时间 × 路径的专家编号，返回全程一致率 C 和平均切换次数 S。"""
    if isinstance(routes, list):
        routes = torch.stack(routes).cpu().numpy()
    changes = np.count_nonzero(routes[1:] != routes[:-1], axis=0)
    return (changes == 0).mean(), changes.mean()


def report_routes(system, mode, routes):
    c, s = consistency(routes)
    print(f'ROUTING\t{system}\t{mode}\t{c:.10g}\t{s:.10g}', flush=True)
