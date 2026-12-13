"""Evaluate and visualize the global, soft and Top1 samplers."""

import shutil

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import torch

from core import phase1, phase2
from core.routing import fixed_routes, report_routes
from .latent_atlas import save_latent_atlas
from .plots import display_coordinates, plot_results, plot_trajectories


def wasserstein_distance(reference, generated):
    """Empirical W1 with equal masses and Euclidean cost in native coordinates."""
    if reference.shape != generated.shape or not len(reference):
        raise ValueError("Expected two equally sized point clouds.")
    cost = cdist(reference, generated)
    rows, cols = linear_sum_assignment(cost)
    return cost[rows, cols].mean()


def plot_gates(folder, sampled_low, history):
    weights = np.asarray(history)
    plt.figure(figsize=(6, 4))
    for sample_idx in range(0, len(sampled_low), max(1, len(sampled_low) // 100)):
        plt.plot(weights[:, sample_idx, 0], alpha=0.7)
    plt.axhline(0.5, color='red', linestyle='--', label='y=0.5')
    plt.xlabel('Diffusion Steps')
    plt.ylabel('Gate Weight of Expert 0')
    plt.title('Gate Weights Trajectories for Expert 0')
    plt.savefig(folder / 'gate_weights_expert0.png', dpi=300)
    plt.close()

    last_weights = weights[-1]
    display_low = display_coordinates(sampled_low)
    fig = plt.figure(figsize=(6 * last_weights.shape[1], 4))
    for expert_id in range(last_weights.shape[1]):
        if display_low.shape[-1] == 2:
            ax = fig.add_subplot(1, last_weights.shape[1], expert_id + 1)
            points = ax.scatter(display_low[:, 0], display_low[:, 1],
                                c=last_weights[:, expert_id], cmap='viridis', vmin=0, vmax=1, s=5)
        else:
            ax = fig.add_subplot(1, last_weights.shape[1], expert_id + 1, projection='3d')
            points = ax.scatter(*display_low.T, c=last_weights[:, expert_id],
                                cmap='viridis', vmin=0, vmax=1, s=5)
        fig.colorbar(points, ax=ax, label='Final gate weight')
        ax.set_title(f'Expert {expert_id}')
    plt.savefig(folder / 'gate_weights_by_expert.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


@torch.no_grad()
def plot_spectra(folder, base, high):
    """Plot observation covariance and the local denoiser score spectrum."""
    centered = high - high.mean(0)
    eigenvalues = torch.linalg.svdvals(centered).square() / (len(high) - 1)
    device = next(base.parameters()).device
    rng = torch.Generator().manual_seed(1)
    sample = high[torch.randint(len(high), (1,), generator=rng)]
    noise = torch.randn(4 * high.shape[-1], high.shape[-1], generator=rng).to(device)
    time = noise.new_full((len(noise), 1), .99)
    noisy = time * sample.to(device) + (1 - time) * noise
    predicted_noise = (noisy - time * base(noisy, time)) / (1 - time)
    spectrum = torch.linalg.svdvals(predicted_noise - predicted_noise.mean(0)).cpu()
    for name, values, ylabel in (("eigen_spectrum_speciation", eigenvalues, "Covariance eigenvalue"),
                                  ("id_spectrum", spectrum, "Predicted-noise singular value")):
        fig, ax = plt.subplots(figsize=(5, 3), layout="constrained")
        ax.semilogy(np.arange(1, len(values) + 1), values.numpy(), ".-")
        ax.set(xlabel="Component", ylabel=ylabel)
        fig.savefig(folder / f"{name}.png", dpi=170)
        plt.close(fig)


@torch.no_grad()
def reconstruction_scores(dataset, train, base, model):
    """在独立测试点上以 t=0.99 重建，按训练集逐维中心化后的整体 RMS 归一化。"""
    from pde.evaluate import reconstruct

    test = dataset.reconstruction_points().to(next(base.parameters()).device)
    train = train.double()
    scale = (train - train.mean(0)).square().mean().sqrt().item()
    scores = {}
    for label, net, hard in (("Phase1", base, None), ("Soft", model, False), ("Top1", model, True)):
        recovered = reconstruct(net, test, hard)
        scores[label] = (recovered.double() - test.double()).square().mean().sqrt().item() / scale
    return scores


def evaluate(folder, dataset, high, low, base, model, noise, ts, tc):
    """Use identical starting noise and the same Phase 2 weights for soft and Top1."""
    soft = folder / "MoE"
    hard = folder / "MoE_hard"
    soft.mkdir(parents=True, exist_ok=True)
    hard.mkdir(exist_ok=True)
    plot_spectra(folder, base, high)
    report_routes(dataset.system, 'fixed', fixed_routes(model, high, ts))
    save_latent_atlas(soft / "latent_atlas.png", model, dataset, low)
    for name in ("latent_atlas.png", "model.pth", "loss.png"):
        if (soft / name).is_file():
            shutil.copy2(soft / name, hard / name)
    kwargs = dict(num_samples=len(noise), steps=100, save_trajectory=True)
    for label, output in (("Phase1", folder), ("Soft", soft), ("Top1", hard)):
        if output == folder:
            samples, frames = phase1.sample(base, dataset, z_inv=noise, **kwargs)
            gates = []
        else:
            samples, frames, gates = phase2.sample(model, dataset, initial_noise=noise,
                                                    t_speciation=ts, hard=output == hard, **kwargs)
        native = plot_results(output, low, samples, dataset)
        if gates:
            report_routes(dataset.system, label.lower(), np.asarray(gates).argmax(-1))
            plot_gates(output, native, gates)
        np.savez(output / "sampled.npz", gt_high=high.numpy(), gt_low=low.numpy(),
                 sampled_high=samples.cpu().numpy(), sampled_low=native)
        score = wasserstein_distance(low.numpy(), native)
        print(f"W1\t{dataset.system}\t{label}\t{score:.8g}", flush=True)
        plot_trajectories(output, low, frames, dataset, t_speciation=ts, t_collapse=tc)
        del frames
    for label, score in reconstruction_scores(dataset, high, base, model).items():
        print(f"NRMSE\t{dataset.system}\t{label}\t{score:.8g}", flush=True)
