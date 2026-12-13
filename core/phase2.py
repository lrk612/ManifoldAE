"""冻结全局 E/D，在同一个 Phase 2 中学习逐专家去噪和跨时间路由。"""

import math

import torch
from torch.utils.data import BatchSampler, DataLoader, RandomSampler

from .packed import PackedExperts
from .sampling import euler


LOSS_LABELS = ('v-loss', '-MI (capped)', 'JS')


def entropy(p):
    return -(p * (p + 1e-8).log()).sum(-1).mean()


def routing_terms(p, q):
    # q 来自同一时间。样本与专家的经验互信息达到 1 比特后，不再奖励细分。
    balance = (entropy(q) - entropy(q.mean(0))).clamp(min=-math.log(2))
    js = entropy(.5*(p+q)) - .5*(entropy(p)+entropy(q))
    return balance, js


def losses(model, x, ts, t_eps=.01, *, packed=None, decode=None):
    """分层时间训练去噪，共享时间衡量分工，两路用同一份噪声。"""
    batch = len(x)
    grid = torch.arange(batch, device=x.device)[:, None]
    u = grid + torch.rand(batch, 1, device=x.device)
    t = (ts + (1-ts)*u/batch).clamp(t_eps, 1-t_eps)
    eps = torch.randn_like(x)
    ae, moe = model.autoencoder, model.moe
    h = ae.encode(t*x + (1-t)*eps, t)
    if packed is None:
        out, p = moe.expert_outputs(h)
    else:
        out, p = packed(h), moe.gate(h).softmax(-1)
    # D 冻结参数，但保留向专家的梯度。速度残差等于 (预测值 - x) / (1 - t)。
    decode = ae.decode if decode is None else decode
    pred = decode(out.flatten(0, 1)).view(batch, p.shape[1], -1)
    err = ((pred - x[:, None]) / (1-t[:, None])).square().mean(-1)
    main = (p * err).sum(-1).mean()

    s = (ts + (1-ts)*torch.rand(1, 1, device=x.device)).clamp(t_eps, 1-t_eps).expand_as(t)
    hs = ae.encode(s*x + (1-s)*eps, s)
    q = moe.gate(hs).softmax(-1)
    balance, js = routing_terms(p, q)
    # 只截断正则项缩放系数的梯度，两路门控都参与反向传播。
    loss = main + main.detach() * (.2*balance + js)
    return loss, torch.stack((main, balance, js)).detach()


def optimizer(model, lr=1e-3, packed=None):
    model.train()
    model.autoencoder.requires_grad_(False).eval()
    device = next(model.parameters()).device
    cuda = device.type == 'cuda'
    experts = model.moe.experts if packed is None else packed
    groups = [{'params': experts.parameters(), 'lr': torch.tensor(lr, device=device)},
              {'params': model.moe.gate.parameters(), 'lr': torch.tensor(.5*lr, device=device)}]
    return torch.optim.Adam(groups, fused=cuda, capturable=cuda)


def schedule(opt, step, total, lr=1e-3):
    # CUDA Graph 外原位更新学习率，最后约为初值的 2.5%。
    if step % 100 == 0:
        c = .5 - .5*math.cos(math.pi*(step/total))
        rate = opt.param_groups[0]['lr']
        rate.fill_(lr * (1 - .975*c))
        opt.param_groups[1]['lr'].copy_(rate * .5)


def fit_batches(model, batches, ts, epochs, steps, *, lr=1e-3, t_eps=.01,
                cuda_graph=True, decode=None):
    """三类数据共用同一套 Phase 2 更新，每批一次 Adam。"""
    if ts is None or not 0 <= ts < 1:
        raise ValueError('Expected t_speciation in [0, 1).')
    device = next(model.parameters()).device
    cuda = device.type == 'cuda'
    packed = PackedExperts(model.moe.experts) if cuda else None
    opt = optimizer(model, lr, packed)
    total = steps * epochs
    history = []

    def update(x):
        opt.zero_grad(set_to_none=True)
        loss, parts = losses(model, x, ts, t_eps, packed=packed, decode=decode)
        loss.backward()
        opt.step()
        return parts

    # 预热计入总步数。整批和尾批各捕获一张图，在图内完成前反向和 Adam 更新。
    graphs = {}
    stream = torch.cuda.Stream(device=device) if cuda else None
    if cuda:
        stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for epoch in range(epochs):
            acc = torch.zeros(3, device=device)
            for j in range(steps):
                i = epoch * steps + j
                schedule(opt, i, total, lr)
                x = next(batches)
                if cuda and cuda_graph and i >= 32:
                    if len(x) not in graphs:
                        static = x.clone()
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, stream=stream):
                            captured = update(static)
                        graphs[len(x)] = static, graph, captured
                    static, graph, parts = graphs[len(x)]
                    static.copy_(x)
                    graph.replay()
                else:
                    parts = update(x)
                acc += parts

            if not torch.isfinite(acc).all():
                raise RuntimeError(f'Non-finite loss at epoch {epoch + 1}')
            history.append((acc / steps).tolist())
            if epoch == 0 or (epoch + 1) % 100 == 0:
                print('P2', epoch + 1, *[round(v, 6) for v in history[-1]], flush=True)
    if cuda:
        torch.cuda.current_stream(device).wait_stream(stream)
        packed.export()
    return history


def train(high_data, model, pred_type='x', loss_type='v', n_epochs=500, batch_size=64,
          lr=1e-3, t_eps=1e-2, t_speciation=None, cuda_graph=True):
    if pred_type != 'x' or loss_type != 'v':
        raise ValueError('Phase 2 uses x-prediction and v-loss.')
    high_data = high_data.to(next(model.parameters()).device)
    sampler = BatchSampler(RandomSampler(high_data), batch_size, drop_last=False)
    loader = DataLoader(high_data, batch_size=None, sampler=sampler)
    batches = (x for _ in range(n_epochs) for x in loader)
    return fit_batches(model, batches, t_speciation, n_epochs, len(loader),
                       lr=lr, t_eps=t_eps, cuda_graph=cuda_graph)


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
