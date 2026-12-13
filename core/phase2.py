"""Phase 2 冻结全局 E/D，训练门控加权的逐专家 v-loss。"""

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import BatchSampler, DataLoader, RandomSampler

from .sampling import euler


def shared_time(x, t_speciation, t_eps=0.01):
    """同批共享扩散时间，使门控均衡项只比较同一噪声强度下的样本。"""
    u = torch.rand((1, 1), device=x.device)
    t = (t_speciation + u * (1 - t_speciation)).clamp(t_eps, 1 - t_eps)
    return t.expand(len(x), 1)


def train(high_data, model, pred_type='x', loss_type='v', n_epochs=500, batch_size=64,
          lr=1e-3, t_eps=1e-2, t_speciation=None, cuda_graph=False):
    if t_speciation is None or not 0 <= t_speciation < 1:
        raise ValueError('Expected t_speciation in [0, 1).')
    if pred_type != 'x' or loss_type != 'v':
        raise ValueError('Phase 2 uses x-prediction and v-loss.')
    device = next(model.parameters()).device
    high_data = high_data.to(device)
    # 以原有的随机顺序整批索引，避免逐行读取 GPU 张量再拼接。
    batches = BatchSampler(RandomSampler(high_data), batch_size, drop_last=False)
    loader = DataLoader(high_data, batch_size=None, sampler=batches)
    model.autoencoder.requires_grad_(False)
    optimizer = optim.Adam(model.moe.parameters(), lr=lr)
    loss_history = []
    model.train()
    model.autoencoder.eval()

    def backward(x_0):
        t = shared_time(x_0, t_speciation, t_eps)
        epsilon = torch.randn_like(x_0)
        x_t = t * x_0 + (1 - t) * epsilon
        h = model.autoencoder.encode(x_t, t)
        outputs, gate_weights = model.moe.expert_outputs(h)

        # 每个专家先独立通过全局 D 预测 x0，再按 Gate 加权各自的 v-loss。
        # D 的参数冻结，但不能 no_grad，否则梯度无法传回专家。
        batch, experts, width = outputs.shape
        predictions = model.autoencoder.decode(outputs.reshape(-1, width))
        predictions = predictions.reshape(batch, experts, -1)
        v_hat = (predictions - x_t[:, None, :]) / (1 - t[:, None, :])
        expert_loss = ((v_hat - (x_0 - epsilon)[:, None, :]) ** 2).mean(dim=-1)
        diffusion_loss = (gate_weights * expert_loss).sum(dim=-1).mean()
        loss_balance, loss_sharpness = model.moe.compute_gate_loss(gate_weights)
        loss = diffusion_loss + 0.01 * loss_balance + 0.01 * loss_sharpness
        optimizer.zero_grad(set_to_none=not cuda_graph)
        loss.backward()
        return torch.stack([diffusion_loss, loss_balance, loss_sharpness]).detach()

    # 时间序列有大量相同形状的小批次。仅重放前向和反向，Adam 仍逐批更新。
    cuda_graph = cuda_graph and device.type == 'cuda'
    graph = None
    for epoch in range(n_epochs):
        epoch_loss = np.zeros(3)
        for x_0 in loader:
            if cuda_graph and epoch > 0 and len(x_0) == batch_size:
                with torch.cuda.device(device):
                    if graph is None:
                        static_x = x_0.clone()
                        graph = torch.cuda.CUDAGraph()
                        # --device 可选非默认卡，捕获流必须和模型在同一块卡上。
                        stream = torch.cuda.Stream(device=device)
                        with torch.cuda.graph(graph, stream=stream):
                            captured = backward(static_x)
                    static_x.copy_(x_0)
                    graph.replay()
                values = captured
            else:
                values = backward(x_0)
            current = values.cpu().numpy()
            if not np.isfinite(current).all():
                raise RuntimeError(f'Non-finite loss at epoch {epoch + 1}')
            optimizer.step()
            epoch_loss += current

        epoch_loss /= len(loader)
        loss_history.append(epoch_loss.tolist())
        if (epoch + 1) % 50 == 0:
            print(f'Epoch {epoch+1}/{n_epochs}, Diffusion Loss: {epoch_loss[0]:.6f}, '
                  f'Balance Loss: {epoch_loss[1]:.6f}, Sharpness Loss: {epoch_loss[2]:.6f}', flush=True)
    return loss_history


def sampling_prediction(model, x_t, t, t_speciation, hard=False):
    """Single prediction path shared by Euler sampling and its Jacobian."""
    if t_speciation is None or t[0].item() < t_speciation:
        return model.autoencoder(x_t, t), None
    prediction, gate_weights = model(x_t, t, hard=hard)
    return prediction, gate_weights.squeeze(-1)


def sample(model, dataset, z_inv=None, pred_type='x', num_samples=2000, steps=50,
           save_trajectory=False, t_speciation=None, t_eps=1e-2, hard=False,
           initial_noise=None, save_jacobian=True, jacobian_batch_size=512):
    if z_inv is not None and initial_noise is not None:
        raise ValueError('Use only one of z_inv and initial_noise.')
    noise = z_inv if initial_noise is None else initial_noise

    def predict(x, t):
        return sampling_prediction(model, x, t, t_speciation, hard)

    return euler(model, dataset, predict, noise, pred_type, num_samples, steps,
                 save_trajectory, t_eps, save_jacobian, jacobian_batch_size)
