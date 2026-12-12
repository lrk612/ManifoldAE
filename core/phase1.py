"""Phase 1 训练全局编码器与解码器，预测干净观测并优化 v-loss。"""

import torch
from torch.utils.data import DataLoader, TensorDataset

from .sampling import euler


def train(high_data, model, pred_type='x', loss_type='v', n_epochs=500, batch_size=64,
          lr=1e-3, t_eps=1e-2):
    if pred_type != 'x' or loss_type != 'v':
        raise ValueError('Expected x-prediction with v-loss.')
    device = next(model.parameters()).device
    loader = DataLoader(TensorDataset(high_data.to(device)), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    history = []
    for epoch in range(n_epochs):
        total = 0.
        for (x,) in loader:
            t = torch.rand((len(x), 1), device=device).clamp(t_eps, 1 - t_eps)
            noise = torch.randn_like(x)
            x_t = t * x + (1 - t) * noise
            v_hat = (model(x_t, t) - x_t) / (1 - t)
            loss = ((v_hat - (x - noise)) ** 2).mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss at epoch {epoch + 1}')
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        history.append(total / len(loader))
        if (epoch + 1) % 50 == 0:
            print(f'Epoch {epoch + 1}/{n_epochs}, Loss: {history[-1]:.6f}', flush=True)
    return history


def sample(model, dataset, z_inv=None, pred_type='x', num_samples=2000, steps=50,
           save_trajectory=False, t_eps=1e-2, save_jacobian=True, jacobian_batch_size=512):
    def predict(x, t):
        return model(x, t), None

    points, frames, _ = euler(model, dataset, predict, z_inv, pred_type, num_samples, steps,
                              save_trajectory, t_eps, save_jacobian, jacobian_batch_size)
    return points, frames
