"""Aligned pre-Euler frames and exact projected Jacobians at every particle."""

import numpy as np
import torch


PROJECTED_VELOCITY_JACOBIAN = 'J(x_t,t)=P^T J_v(x_t,t) P'


def velocity_from_prediction(prediction, x_t, t, pred_type):
    """Return the same velocity used in the Euler sampler."""
    if pred_type == 'x':
        return (prediction - x_t) / (1 - t)
    if pred_type == 'eps':
        return (x_t - prediction) / t
    if pred_type == 'v':
        return prediction
    raise ValueError(f'Unknown prediction type: {pred_type}')


def projected_velocity_jacobians(x_t, t, prediction_for, projection_matrix,
                                  pred_type='x', batch_size=512):
    """Compute J[n,a,b]=P[:,a]^T J_v(x_t[n]) P[:,b].

    The project models are pointwise in the batch dimension. A summed output
    coordinate therefore yields the exact per-particle gradient, not an average.
    Soft routing stays in the graph. Hard routing gives its active branch's
    local derivative; no derivative across a discontinuous routing boundary is
    implied. No particle selection, finite differences, or 2D lifting is used.
    """
    if batch_size < 1 or len(x_t) < 1:
        raise ValueError('At least one particle and a positive batch size are required.')
    projection = torch.as_tensor(projection_matrix, device=x_t.device, dtype=x_t.dtype)
    if projection.ndim != 2 or projection.shape[0] != x_t.shape[1]:
        raise ValueError('Projection must have shape [ambient dimension, coordinate dimension].')
    blocks = []
    with torch.enable_grad():
        for start in range(0, len(x_t), batch_size):
            points = x_t[start:start + batch_size].detach().requires_grad_(True)
            times = t[start:start + batch_size].detach()
            prediction = prediction_for(points, times)
            projected = velocity_from_prediction(prediction, points, times, pred_type) @ projection
            rows = []
            for axis in range(projection.shape[1]):
                gradient, = torch.autograd.grad(
                    projected[:, axis].sum(), points,
                    retain_graph=axis + 1 < projection.shape[1])
                rows.append(gradient @ projection)
            blocks.append(torch.stack(rows, dim=1).detach().cpu().numpy())
    return np.concatenate(blocks, axis=0)


def record_trajectory_frame(x_t, eps_hat, v_hat, t, prediction_for=None,
                            projection_matrix=None, pred_type='x', batch_size=512):
    """Copy one (x_t,t,eps_hat,v_hat) before its Euler update."""
    frame = {
        name: value.detach().cpu().numpy().copy()
        for name, value in [('x_t', x_t), ('eps_hat', eps_hat), ('v_hat', v_hat)]
    }
    times = t.detach().cpu().numpy()
    if not np.all(times == times[0]):
        raise ValueError('A trajectory frame must have a single shared time.')
    frame['t'] = float(times[0, 0])
    if prediction_for is not None:
        frame['projected_jacobian'] = projected_velocity_jacobians(
            x_t, t, prediction_for, projection_matrix, pred_type, batch_size)
    return frame
