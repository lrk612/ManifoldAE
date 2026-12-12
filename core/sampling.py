"""流形数据的 Euler 采样及可选的投影 Jacobian 记录。"""

import torch

from .trajectory_jacobian import record_trajectory_frame, velocity_from_prediction


@torch.no_grad()
def euler(model, dataset, predict, noise, pred_type, num_samples, steps,
          save_trajectory, t_eps, save_jacobian, jacobian_batch_size):
    if steps < 2:
        raise ValueError('Euler sampling requires at least two time points.')
    device = next(model.parameters()).device
    if noise is None:
        noise = torch.randn(num_samples, dataset.high_dim, device=device)
    x = noise.clone().to(device)
    times = torch.linspace(t_eps, 1 - t_eps, steps, device=device)
    interval = times[1] - times[0]
    frames = [] if save_trajectory else None
    gates = []
    model.eval()

    def prediction_for(points, t):
        return predict(points, t)[0]

    # 在每次 Euler 更新前记录同一时刻的位置、速度和 Jacobian。
    for time in times:
        t = time.expand(len(x), 1)
        prediction, weights = predict(x, t)
        if weights is not None:
            gates.append(weights.cpu().numpy())
        velocity = velocity_from_prediction(prediction, x, t, pred_type)
        if save_trajectory:
            frames.append(record_trajectory_frame(
                x, x - t * velocity, velocity, t,
                prediction_for=prediction_for if save_jacobian else None,
                projection_matrix=dataset.projection_matrix[:, :3], pred_type=pred_type,
                batch_size=jacobian_batch_size))
        x = x + velocity * interval
    return x, frames, gates
