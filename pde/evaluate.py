"""Evaluate unconditional PDE samples and reconstructions on the held-out fields."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
from scipy.optimize import linear_sum_assignment, linprog
from scipy.sparse import coo_matrix
from scipy.spatial.distance import cdist
import torch

from core.phase2 import sampling_prediction
from core.routing import fixed_routes, report_routes
from .plots import plot_field, plot_gate, plot_gate_atlas, vorticity


SAMPLES = 192


@torch.no_grad()
def sample(model, noise, split_time=None, hard=False, *, routes=None):
    points = noise.clone()
    times = torch.linspace(.01, .99, 100, device=points.device)
    interval = times[1] - times[0]
    frames = []
    for index, time in enumerate(times):
        condition = time.expand(len(points), 1)
        if split_time is None:
            prediction = model(points, condition)
        else:
            prediction, gate = sampling_prediction(model, points, condition, split_time, hard=hard)
            if routes is not None and gate is not None:
                routes.append(gate.argmax(-1))
        points = points + (prediction - points) * (interval / (1 - time))
        if index % 4 == 0 or index == len(times) - 1:
            frames.append(points[0].cpu())
    return points, torch.stack(frames)


@torch.no_grad()
def reconstruct(model, test, hard):
    outputs = []
    for points in test.split(96):
        t = points.new_full((len(points), 1), .99)
        if hard is None:
            reconstructed = model(t * points, t)
        else:
            reconstructed, _ = sampling_prediction(model, t * points, t, 0, hard=hard)
        outputs.append(reconstructed)
    return torch.cat(outputs)


def generation_distance(truth, generated):
    distances = cdist(truth.cpu().numpy(), generated.cpu().numpy(), 'euclidean')
    n_truth, n_generated = distances.shape
    if n_truth == n_generated:
        rows, columns = linear_sum_assignment(distances)
        mean_cost = distances[rows, columns].mean()
    else:
        # Cylinder has 100 real test frames. Evaluate uniform transport to all
        # 192 generated fields without reusing or moving held-out frames.
        edges = np.arange(distances.size)
        rows = np.r_[edges // n_generated, n_truth + edges % n_generated]
        constraints = coo_matrix((np.ones(2 * len(edges)), (rows, np.tile(edges, 2))),
                                 shape=(n_truth + n_generated, len(edges))).tocsr()
        marginal = np.r_[np.full(n_truth, 1 / n_truth), np.full(n_generated, 1 / n_generated)]
        transport = linprog(distances.ravel(), A_eq=constraints, b_eq=marginal,
                            bounds=(0, None), method='highs')
        if not transport.success:
            raise RuntimeError(transport.message)
        mean_cost = transport.fun
    return mean_cost / np.sqrt(truth.shape[-1])


def plot_animation(path, system, data, frames):
    if len(data['field_shape']) < 3:
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        values = frames.numpy()
        line, = ax.plot(values[0])
        ax.set(xlim=(0, values.shape[-1] - 1), ylim=(values.min(), values.max()), xlabel='x', ylabel='u')
        update = line.set_ydata
    else:
        fields = frames.reshape(-1, *data['field_shape']).numpy()
        values = (vorticity(fields) if system == 'cylinder' else fields)[:, 0]
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        end = max(1e-6, float(np.nanmax(np.abs(values[-8:]))))
        picture = ax.imshow(values[0], cmap='RdBu_r', origin='lower', vmin=-end, vmax=end)
        ax.set_axis_off()

        def update(frame):
            picture.set_data(frame)
    ax.set_title('Diffusion sampling')
    animation = FuncAnimation(fig, update, frames=values)
    animation.save(path, writer=PillowWriter(fps=8), dpi=85)
    plt.close(fig)


def gate_weights(model, points):
    weights = []
    for x in points.split(96):
        t = x.new_full((len(x), 1), .99)
        h = model.autoencoder.encode(t * x, t)
        weights.append(model.moe.expert_outputs(h)[1])
    return torch.cat(weights).cpu().numpy()


@torch.no_grad()
def evaluate(system, data, phase1, mixture, center, scale, split_time, axes, base, output):
    """Report phase1, soft and Top1 with identical held-out points and noise."""
    test = data['test'].flatten(0, 1).to(center.device)

    def evenly_spaced(points, count):
        indices = torch.linspace(0, len(points) - 1, min(count, len(points)), device=points.device).long()
        return points[indices]

    def fields(points):
        return (points * scale + center).cpu().numpy()

    sequence = (test - center) / scale
    normalized = evenly_spaced(sequence, 1000)
    # 周期 FHN 直接从完整的留出段中抽取 192 帧。
    truth = evenly_spaced(sequence if system == 'fhn_stable' else normalized, SAMPLES)
    # LO 和 KS 用训练段等距取 2048 帧计算评估尺度。
    # FHN 周期版使用全部 4096 帧。其余原始训练段本身不足 2048 帧。
    reference_scale = data['evaluation_scale']
    if system in ('lo', 'ks'):
        reference = evenly_spaced(data['train'].flatten(0, 1), 2048).to(center.device)
        reference_scale = (reference - reference.mean(dim=0)).square().mean().sqrt()
    score_scale = scale.item() / reference_scale.item()
    noise = torch.randn((SAMPLES, truth.shape[-1]),
                        generator=torch.Generator().manual_seed(20261129)).to(center.device)
    print(f'Matching {len(truth)} reference fields to {len(noise)} samples.', flush=True)
    report_routes(system, 'fixed', fixed_routes(mixture, truth, split_time))
    for label, folder, model, hard in (
        ('phase1', base, phase1, None),
        ('soft', output / 'MoE', mixture, False),
        ('top1', output / 'MoE_hard', mixture, True),
    ):
        folder.mkdir(parents=True, exist_ok=True)
        routes = []
        samples, frames = sample(model, noise, split_time if hard is not None else None,
                                 bool(hard), routes=routes)
        if routes:
            report_routes(system, label, routes)
        recovered = reconstruct(model, normalized, hard)
        nrmse = (recovered - normalized).square().mean().sqrt().item() * score_scale
        distance = generation_distance(truth, samples) * score_scale
        print(f'PDE_SCORE\t{system}\t{label}\t{nrmse:.7g}\t{distance:.7g}', flush=True)
        np.savez_compressed(folder / 'sampled.npz', gt_high=fields(truth), sampled_high=fields(samples))
        plot_field(folder / 'sample.png', system, data['field_shape'], data['channels'],
                   {'Held-out fields': fields(evenly_spaced(truth, 4)), 'Generated fields': fields(samples[:4])})
        observed = evenly_spaced(normalized, 4)
        rec = evenly_spaced(recovered, 4)
        plot_field(folder / 'reconstruction.png', system, data['field_shape'], data['channels'],
                   {'Ground truth': fields(observed), 'Reconstruction': fields(rec),
                    'Error': ((rec - observed) * scale).cpu().numpy()})
        plot_animation(folder / 'trajectories.gif', system, data, frames * scale.cpu() + center.cpu())

    # 两个目录可视化同一 gate 的 softmax 概率。Top1 仅改变生成时的选取方式。
    projected = (normalized @ axes).cpu().numpy()
    routes = gate_weights(mixture, sequence)
    indices = evenly_spaced(torch.arange(len(sequence), device=center.device), 1000).cpu().numpy()
    weights = routes[indices]
    counts = np.bincount(weights.argmax(1), minlength=mixture.moe.n_experts)
    print('GATE\t' + '\t'.join(str(x) for x in counts), flush=True)
    for folder in (output / 'MoE', output / 'MoE_hard'):
        plot_gate_atlas(folder / 'gate_weights_by_expert.png', system, projected, weights)
        plot_gate(folder / 'gate_weights_over_time.png', system, routes, data['dt'])
