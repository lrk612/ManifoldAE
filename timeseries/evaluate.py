"""在所有有效测试样本上评估重建，并用固定噪声比较三种无条件生成方式。"""
import shutil

import numpy as np
import torch

from core.model import decode_soft
from core.routing import fixed_routes, report_routes
from pde.evaluate import SAMPLES, generation_distance, reconstruct, sample
from .plots import plot_gates, plot_reconstruction, plot_samples, plot_trace


MODES = ('phase1', 'soft', 'top1')


def decode(x, base, model, *, decoder=None):
    """共享一次编码和专家前向，返回全局、软路由、硬路由重建和原始门控概率。"""
    t = x.new_full((len(x), 1), .99)
    h = base.encode(t * x, t)
    features, gate = model.moe.expert_outputs(h)
    decoder = base.decode if decoder is None else decoder
    soft = decode_soft(decoder, features, gate)
    hard = features[torch.arange(len(x), device=x.device), gate.argmax(1)]
    return torch.stack([decoder(h), soft, decoder(hard)]), gate


def _measure(ds, base, model, device):
    # 窗口按当前、上一时刻、更早时刻排列。每个测试窗口只贡献一个当前值。
    n = 0
    error = torch.zeros((3, ds.width), dtype=torch.float64, device=device)
    # CAMELSH 超过一亿个测试窗口。复用冻结解码器的矩阵实现，定期核对原始卷积。
    fast = base.folded_decode() if ds.name == 'camel' else None
    batch_size = 4096 if fast is not None else 2048
    for step, (_, x) in enumerate(ds.stream(ds.test, batch_size)):
        if fast is not None and step % 2500 == 0:
            ref, _ = decode(x[:512], base, model)
            check, _ = decode(x[:512], base, model, decoder=fast)
            torch.testing.assert_close(check, ref, atol=5e-5, rtol=5e-5)
        y, _ = decode(x, base, model, decoder=fast)
        error += (y - x).square().sum(1, dtype=torch.float64)
        n += len(x)
    if n != len(ds.test):
        raise ValueError('Test stream size does not match the number of test windows.')
    if not torch.isfinite(error).all():
        raise ValueError('Non-finite reconstruction error.')
    full = (error.mean(1) / n).sqrt().cpu().numpy()
    end = (error[:, :ds.C].mean(1) / n).sqrt().cpu().numpy()
    return full, end


@torch.no_grad()
def evaluate(ds, base, model, ts, mean, axes, folder, output):
    paths = (folder, output / 'MoE', output / 'MoE_hard')
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)

    # 用相同的留出样本、初始噪声及训练集 PCA 坐标比较三种模式。
    n = len(ds.test)
    if n == 0:
        raise ValueError('No valid test windows.')
    device = next(base.parameters()).device
    precision = torch.float64 if n > 2**24 else torch.float32
    ranks = torch.linspace(0, n - 1, SAMPLES, device=device, dtype=precision).long()
    truth = ds.from_ranks(ds.test, ranks.cpu().numpy())
    noise = torch.randn(truth.shape, generator=torch.Generator().manual_seed(20261129)).to(device)
    report_routes(ds.name, 'fixed', fixed_routes(model, truth, ts))

    # 确认共享前向与逐模式推理一致。
    probe, _ = decode(truth, base, model)
    for j, hard in enumerate((None, False, True)):
        ref = reconstruct(base if hard is None else model, truth, hard)
        torch.testing.assert_close(probe[j], ref, atol=5e-4, rtol=1e-4)
    full, end = _measure(ds, base, model, device)

    # 轨迹和门控图只沿单站连续观测绘制，避免跨节点或跨缺测时段连线。
    node, start, series = ds.first_trace()
    recovered, weights = decode(series, base, model)
    print('TRACE', ds.name, 'node index', node, 'start', start, 'length', len(series), 'id', ds.ids[node])
    mean, axes = mean.numpy(), axes.numpy()
    reference, series = truth.cpu().numpy(), series.cpu().numpy()
    projected = (series - mean) @ axes
    for j, (mode, path) in enumerate(zip(MODES, paths)):
        routes = []
        gen, frames = sample(base if j == 0 else model, noise, None if j == 0 else ts,
                             j == 2, routes=routes)
        if routes:
            report_routes(ds.name, mode, routes)
        w = generation_distance(truth, gen)
        print(f'SCORE {ds.name} {mode} W1={w:.7f} full={full[j]:.7f} end={end[j]:.7f}', flush=True)
        generated = gen.cpu().numpy()
        np.savez_compressed(path / 'sampled.npz', gt_high=reference, sampled_high=generated)
        plot_samples(path, (reference - mean) @ axes, (generated - mean) @ axes, frames.numpy(), ds)
        decoded = recovered[j].cpu().numpy()
        plot_reconstruction(path, series[:, :ds.C], decoded[:, :ds.C])
        plot_trace(path, projected, (decoded - mean) @ axes, ds.name)

    # 两个路由模式共用门控概率。
    plot_gates(paths[1], projected, weights.cpu().numpy())
    for filename in ('gate_weights_by_expert.png', 'gate_weights_over_time.png'):
        shutil.copy2(paths[1] / filename, paths[2] / filename)
