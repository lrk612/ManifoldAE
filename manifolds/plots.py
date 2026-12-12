"""Synthetic reference plots, sampling trajectories and projected Jacobian diagnostics."""

import os

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from core.trajectory_jacobian import PROJECTED_VELOCITY_JACOBIAN


def display_coordinates(points):
    return points[..., :3]


def display_projection(dataset):
    return dataset.projection_matrix[:, :3]


def plot_results(folder, low, generated, dataset):
    """Keep 4D native coordinates for Klein metrics and use a 3D view only for plots."""
    reference = display_coordinates(low.cpu().numpy())
    sampled = dataset.project_down(generated.cpu().numpy())
    view = display_coordinates(sampled)
    fig = plt.figure(figsize=(10, 5), layout="constrained")
    for i, (points, label, color) in enumerate(((reference, "Ground truth", "tab:blue"),
                                               (view, "Generated", "tab:orange")), start=1):
        projection = "3d" if points.shape[1] == 3 else None
        ax = fig.add_subplot(1, 2, i, projection=projection)
        ax.scatter(*points.T, color=color, s=5, alpha=.5)
        ax.set_title(label + (" (3D view)" if low.shape[1] > 3 else ""))
        for column, axis in zip(reference.T, ("x", "y", "z")):
            getattr(ax, f"set_{axis}lim")(column.min()-.1, column.max()+.1)
        if projection is None:
            ax.set_aspect("equal")
        elif dataset.system in ("swiss", "s_curve"):
            ax.view_init(4, -72)
    fig.savefig(folder / "sample.png", dpi=200)
    plt.close(fig)
    return sampled


def _trajectory_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _trajectory_limits(positions, ground_truth, dataset):
    if getattr(dataset, 'system', None) == 'circle':
        # A centered square containing 90% of the pooled particle positions.
        # Use the same limits on both axes and in every frame of this run.
        square_radii = np.max(np.abs(np.concatenate(positions, axis=0)), axis=1)
        bound = float(np.quantile(square_radii, 0.9))
        if bound > 0:
            return np.array([[-bound, bound], [-bound, bound]])
    # Use every particle in every frame; noisy early states must remain visible.
    lower = np.minimum(ground_truth.min(axis=0),
                       np.min([p.min(axis=0) for p in positions], axis=0))
    upper = np.maximum(ground_truth.max(axis=0),
                       np.max([p.max(axis=0) for p in positions], axis=0))
    padding = np.maximum((upper - lower) * 0.08, 0.1)
    return np.stack((lower - padding, upper + padding), axis=1)


def _trajectory_time_guides(ax, cursor, t_speciation, t_collapse):
    if cursor is not None:
        ax.axvline(cursor, color='black', linestyle='--')
    for value, color, name in ((t_speciation, 'red', 'Speciation'),
                               (t_collapse, 'purple', 'Collapse')):
        if value is not None:
            ax.axvline(float(value), color=color, linestyle='--',
                       label=f'{name}: t={float(value):.4f}')


def _trajectory_velocity_plot(ax, times, magnitudes, t_speciation, t_collapse, current=None):
    ax.plot(times, magnitudes, '.-', markersize=3)
    cursor = times[current] if current is not None else None
    _trajectory_time_guides(ax, cursor, t_speciation, t_collapse)
    if current is not None:
        ax.scatter([cursor], [magnitudes[current]], color='black', s=18, zorder=5)
    if t_speciation is not None or t_collapse is not None:
        ax.legend(frameon=False, loc='upper left')
    ax.set_xlabel('Sampling time t')
    ax.set_ylabel('Average velocity magnitude')


def _jacobian_median_plot(ax, times, medians, current, t_speciation, t_collapse, labels):
    for values, label in zip(medians.T, labels):
        line, = ax.plot(times, values, '.-', markersize=3, label=label)
        ax.scatter([times[current]], [values[current]], color=line.get_color(), s=24, zorder=5)
    _trajectory_time_guides(ax, times[current], t_speciation, t_collapse)
    # Matplotlib otherwise derives the x-axis from finite medians and the
    # cursor. Early frames with no reliable branch can then move the axes.
    padding = max(float(np.ptp(times)), 1e-6) * .05
    ax.set_xlim(float(times.min()) - padding, float(times.max()) + padding)
    ax.set_xlabel('Sampling time t')
    ax.set_ylabel('Median response magnitude')
    ax.set_title(f'Frame {current + 1}/{len(times)} | t={times[current]:.6f}')
    ax.legend(frameon=False, loc='upper left')


def _plot_jacobian_fields(log_dir, frames, positions, times, ground_truth, dataset,
                          t_speciation=None, t_collapse=None):
    """Draw two dataset-provided directional responses and their time curves."""
    from matplotlib.colors import SymLogNorm

    positions = np.stack(positions)
    matrices = np.stack([_trajectory_numpy(frame['projected_jacobian']) for frame in frames])
    view_only = dataset.projection_matrix.shape[-1] > 3
    dimension = positions.shape[-1]
    if dimension not in (2, 3) or matrices.shape != (*positions.shape, dimension):
        raise ValueError('Expected one 2D or 3D square Jacobian at each particle.')
    if not np.isfinite(matrices).all() or not np.isfinite(positions).all():
        raise ValueError('Cannot plot non-finite particle positions or Jacobians.')
    # One cube (or square) covers the pooled P90 of particle positions.
    # Its limits are shared by both fields and every frame.
    radii = np.max(np.abs(positions), axis=-1)
    bound = float(np.quantile(radii, .90))
    if bound <= 0:
        bound = max(float(np.max(radii)), float(np.max(np.abs(ground_truth))), 1.0)
    limits = np.tile([-bound, bound], (dimension, 1))
    inside = radii <= bound
    visible_truth = ground_truth[np.max(np.abs(ground_truth), axis=1) <= bound]
    times = np.asarray(times)
    if times.shape != (len(positions),) or not np.isfinite(times).all():
        raise ValueError('Each Jacobian frame needs one finite sampling time.')

    direction_shape = (*positions.shape[:2], 2, dimension)
    provider, labels, definition = dataset.jacobian_direction_provider(ground_truth)
    directions = np.empty(direction_shape, dtype=matrices.dtype)
    defined = np.empty(positions.shape[:2], dtype=bool)
    ambiguous = np.empty_like(defined)
    for index, (points, time) in enumerate(zip(positions, times)):
        frame_directions, valid, uncertain = provider(points, float(time))
        directions[index] = frame_directions
        defined[index] = valid
        ambiguous[index] = uncertain & valid
    if len(labels) != 2:
        raise ValueError('Each dataset must provide exactly two perturbation directions.')
    directions[~defined] = 0
    if not np.isfinite(directions).all():
        raise ValueError('Direction provider returned non-finite perturbations.')
    if not np.allclose(np.linalg.norm(directions[defined], axis=-1), 1, atol=2e-5):
        raise ValueError('Direction provider must return two unit perturbations per defined point.')
    responses = np.einsum('fpoi,fpki->fpko', matrices, directions)
    if not np.isfinite(responses).all():
        raise ValueError('Cannot plot non-finite directional responses.')
    norms = np.linalg.norm(responses, axis=-1)
    reliable = defined & ~ambiguous
    counts = reliable.sum(axis=1)
    medians = np.stack([np.median(values[mask], axis=0) if mask.any() else np.full(2, np.nan)
                        for values, mask in zip(norms, reliable)])

    if dimension == 3:
        from .jacobian_3d_arrows import plot_jacobian_arrows_3d
    strengths = norms[defined]
    maximum = float(strengths.max()) if strengths.size else 0.0
    length_cap = float(np.quantile(strengths, .99)) if strengths.size else 0.0
    if length_cap <= 0:
        length_cap = maximum if maximum > 0 else 1.0
    color_max = maximum if maximum > 0 else 1.0
    length_reference = length_cap * .005
    color_linthresh = length_cap * .05
    span = float(np.max(limits[:, 1] - limits[:, 0]))
    arrow_scale = np.log1p(length_cap / length_reference) / (.065 * span)
    normalization = SymLogNorm(linthresh=color_linthresh, vmin=0, vmax=color_max, base=10)
    colorbar_source = plt.cm.ScalarMappable(norm=normalization, cmap='viridis')

    field_dir = os.path.join(log_dir, 'jacobian_fields')
    os.makedirs(field_dir, exist_ok=True)
    np.savez_compressed(
        os.path.join(log_dir, 'jacobian_fields.npz'),
        t=times, positions=positions, jacobians=matrices,
        projection_matrix=_trajectory_numpy(display_projection(dataset)),
        frame_alignment='pre_euler_update', definition=PROJECTED_VELOCITY_JACOBIAN,
        matrix_axes='frame, particle, output_coordinate, input_coordinate',
        vector_definition=definition, direction_labels=np.asarray(labels),
        input_directions=directions, directional_responses=responses,
        input_direction_axes='frame, particle, direction, input_coordinate',
        directional_response_axes='frame, particle, direction, output_coordinate',
        direction_defined=defined, direction_ambiguous=ambiguous,
        median_response_norms=medians, median_sample_count=counts,
        median_time_axis='fixed_full_sampling_range',
        coordinate_limits=limits, coordinate_limits_policy='pooled_p90_max_abs',
        view_kind=f'{dimension}d',
        arrow_scale=arrow_scale, arrow_width=.0022, length_cap=length_cap,
        length_reference=length_reference, length_cap_quantile=.99,
        length_mapping='log1p(min(magnitude, length_cap) / length_reference)',
        color_limits=np.asarray([0, color_max]), color_norm='symlog',
        color_linthresh=color_linthresh,
        color_definition=('unscaled directional-response norm in the 3D view' if view_only else
                          'unscaled directional-response norm in original coordinates'),
        sample_count=np.full(len(positions), positions.shape[1]))

    gif_path = os.path.join(log_dir, 'jacobian_fields.gif')
    with imageio.get_writer(gif_path, mode='I', fps=15, loop=0) as writer:
        for index in tqdm(range(len(frames)), desc='Plotting all-particle directional responses'):
            points = positions[index]
            valid = defined[index] & inside[index]
            alpha = np.where(ambiguous[index, valid], .20, .64)
            fig = plt.figure(figsize=(16, 5), dpi=100)
            grid = fig.add_gridspec(1, 4, width_ratios=(1, 1, .05, 1.28),
                                   left=.055, right=.98, bottom=.16, top=.82, wspace=.32)
            projection = '3d' if dimension == 3 else None
            axes = [fig.add_subplot(grid[0, column], projection=projection) for column in range(2)]
            color_ax = fig.add_subplot(grid[0, 2])
            curve_ax = fig.add_subplot(grid[0, 3])
            _jacobian_median_plot(curve_ax, times, medians, index, t_speciation, t_collapse, labels)
            for column, ax in enumerate(axes):
                strength = norms[index, valid, column]
                display_length = np.log1p(np.minimum(strength, length_cap) / length_reference)
                factor = np.divide(display_length, strength, out=np.zeros_like(strength), where=strength > 0)
                vectors = responses[index, valid, column] * factor[:, None]
                ax.set(xlim=limits[0], ylim=limits[1], xlabel='x', ylabel='y')
                if dimension == 3:
                    ax.set(zlim=limits[2], zlabel='z')
                    ax.set_box_aspect(np.ptp(limits, axis=1))
                    if dataset.system in ('swiss', 's_curve'):
                        ax.view_init(4, -72)
                    ax.scatter(*visible_truth.T, s=2, color='0.65', alpha=.25, depthshade=False)
                    if valid.any():
                        plot_jacobian_arrows_3d(ax, points[valid], vectors / arrow_scale,
                                                strength, normalization, alpha)
                else:
                    ax.scatter(*visible_truth.T, s=2, color='0.75', alpha=.3, rasterized=True)
                    if valid.any():
                        ax.quiver(*points[valid].T, *vectors.T, strength, cmap='viridis',
                                  norm=normalization, angles='xy', scale_units='xy', scale=arrow_scale,
                                  width=.0022, alpha=alpha, minlength=0, pivot='tail')
                    ax.set_aspect('equal', adjustable='box')
                value = f'{medians[index, column]:.3g}' if counts[index] else 'unavailable'
                ax.set_title(f'{labels[column]} | median: {value}')
            fig.colorbar(colorbar_source, cax=color_ax)
            color_ax.set_title('Response norm\n(symlog)', fontsize=8, pad=10)
            outside = ~inside[index]
            status = f'{len(points)} particles'
            if counts[index] < len(points):
                status += f' | {counts[index]} with reliable directions'
            if outside.any():
                status += f' | {outside.sum()} outside view'
            title = f'{dataset.system}: velocity response to local perturbations'
            if view_only:
                title += ' (3D view)'
            fig.suptitle(f'{title}\nt={times[index]:.6f} | frame {index + 1}/{len(frames)} | {status}',
                         fontsize=13, y=.98)
            note = 'Colors show response norms. Arrow lengths use a capped log scale.'
            if ambiguous[index].any():
                note += ' Faint arrows mark uncertain locations.'
            fig.text(.5, .04, note, ha='center', fontsize=9)
            filename = os.path.join(field_dir, f'step_{index:03d}.png')
            fig.savefig(filename, dpi=100)
            writer.append_data(imageio.imread(filename))
            plt.close(fig)
    print(f'Saved all-particle Jacobian GIF to {gif_path}')


def plot_trajectories(log_dir, gt_low, trajectories, dataset, t_speciation=None, t_collapse=None):
    """Plot trajectories and Jacobian fields from the state preceding each Euler update."""
    frames = list(trajectories)
    if not frames:
        return
    trajectory_dir = os.path.join(log_dir, 'trajectories')
    os.makedirs(trajectory_dir, exist_ok=True)
    gt_low = _trajectory_numpy(gt_low)
    ground_truth = display_coordinates(gt_low)
    states = [_trajectory_numpy(frame['x_t']) for frame in frames]
    velocities = [_trajectory_numpy(frame['v_hat']) for frame in frames]
    positions = [display_coordinates(_trajectory_numpy(dataset.project_down(state))) for state in states]
    if not all(np.isfinite(points).all() for points in positions):
        raise ValueError('Cannot plot non-finite trajectory positions.')
    times = np.asarray([float(_trajectory_numpy(frame['t']).reshape(-1)[0]) for frame in frames])
    magnitudes = np.asarray([np.linalg.norm(velocity, axis=1).mean() for velocity in velocities])
    limits = _trajectory_limits(positions, ground_truth, dataset)
    fig, ax = plt.subplots(figsize=(6, 4))
    _trajectory_velocity_plot(ax, times, magnitudes, t_speciation, t_collapse)
    ax.set_title('Average velocity magnitude')
    fig.tight_layout()
    fig.savefig(os.path.join(log_dir, 'velocity_magnitude.png'), dpi=300)
    plt.close(fig)
    gif_path = os.path.join(log_dir, 'trajectories.gif')
    label = 'Sampled particles (3D view)' if gt_low.shape[-1] > 3 else 'Sampled particles'
    with imageio.get_writer(gif_path, mode='I', fps=15, loop=0) as writer:
        for index, points in tqdm(enumerate(positions), total=len(frames), desc='Plotting trajectories'):
            fig = plt.figure(figsize=(11, 5), dpi=100)
            ax1 = fig.add_subplot(1, 2, 1, projection='3d' if points.shape[1] == 3 else None)
            if points.shape[1] == 2:
                ax1.scatter(points[:, 0], points[:, 1], s=5, c='orange', alpha=0.5)
                ax1.set_aspect('equal', adjustable='box')
            elif points.shape[1] == 3:
                ax1.scatter(points[:, 0], points[:, 1], points[:, 2], s=5, c='orange', alpha=0.5)
                ax1.set_zlim(limits[2])
                ax1.set_zlabel('z')
                if dataset.system in ('swiss', 's_curve'):
                    ax1.view_init(4, -72)
            else:
                raise ValueError('Trajectory plots require two or three original coordinates.')
            ax1.set_xlim(limits[0])
            ax1.set_ylim(limits[1])
            ax1.set_xlabel('x')
            ax1.set_ylabel('y')
            stamp = f't={times[index]:.6f}'
            ax1.set_title(f'{label} | {stamp}')
            ax2 = fig.add_subplot(1, 2, 2)
            _trajectory_velocity_plot(ax2, times, magnitudes, t_speciation, t_collapse, current=index)
            ax2.set_title(f'Frame {index + 1}/{len(frames)} | {stamp}')
            fig.subplots_adjust(left=0.07, right=0.98, bottom=0.12, top=0.89, wspace=0.3)
            filename = os.path.join(trajectory_dir, f'step_{index:03d}.png')
            fig.savefig(filename, dpi=100)
            plt.close(fig)
            writer.append_data(imageio.imread(filename))
    print(f'Saved trajectory GIF to {gif_path}')
    has_jacobian = [frame.get('projected_jacobian') is not None for frame in frames]
    if any(has_jacobian):
        if not all(has_jacobian):
            raise ValueError('Jacobian fields require a real timestamp and a matrix for every frame.')
        _plot_jacobian_fields(log_dir, frames, positions, times, ground_truth, dataset,
                              t_speciation=t_speciation, t_collapse=t_collapse)
