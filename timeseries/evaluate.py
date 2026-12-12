"""在留出的时间段上评估单帧生成和重建。"""

import shutil

import numpy as np
import torch

from pde.evaluate import SAMPLES, gate_weights, generation_distance, reconstruct, sample
from .plots import plot_gates, plot_reconstruction, plot_samples, plot_trajectory


@torch.no_grad()
def evaluate(system, test, times, base, mixture, split_time, axes, folder, output):
    # 与 PDE 同样按通道数归一化 W1。标准化后训练段 RMS 为 1。
    selected = torch.linspace(0, len(test) - 1, SAMPLES, device=test.device).long()
    truth = test[selected]
    noise = torch.randn(truth.shape, generator=torch.Generator().manual_seed(20261129)).to(test.device)
    for name, path, model, hard in (
        ('phase1', folder, base, None),
        ('soft', output / 'MoE', mixture, False),
        ('top1', output / 'MoE_hard', mixture, True),
    ):
        path.mkdir(parents=True, exist_ok=True)
        samples, frames = sample(model, noise, None if hard is None else split_time, bool(hard))
        recovered = reconstruct(model, test, hard)
        distance = generation_distance(truth, samples)
        nrmse = (recovered - test).square().mean().sqrt().item()
        print(f'TS_SCORE\t{system}\t{name}\tW1={distance:.8g}\tNRMSE={nrmse:.8g}', flush=True)
        reference, generated = truth.cpu().numpy(), samples.cpu().numpy()
        np.savez_compressed(path / 'sampled.npz', gt_high=reference, sampled_high=generated)
        plot_samples(path, reference, generated, frames.numpy(), axes.numpy())
        original, decoded = test.cpu().numpy(), recovered.cpu().numpy()
        plot_reconstruction(path, original, decoded)
        plot_trajectory(path, original, decoded, axes.numpy(), times, system)

    # 两个采样模式共用同一个 gate，图中均展示硬选择前的概率。
    weights = gate_weights(mixture, test)
    counts = np.bincount(weights.argmax(1), minlength=weights.shape[1])
    print(f'GATE\t{system}\t{counts.tolist()}', flush=True)
    plot_gates(output / 'MoE', (test.cpu() @ axes).numpy(), weights)
    for name in ('gate_weights_by_expert.png', 'gate_weights_over_time.png'):
        shutil.copy2(output / 'MoE' / name, output / 'MoE_hard' / name)
