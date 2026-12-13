"""固定每轮更新次数，两阶段分别训练全局去噪器和低维专家。"""

import torch

from core.phase2 import shared_time


PHASE1_EPOCHS, PHASE2_EPOCHS = 2000, 1000
STEPS, BATCH = 72, 256


def losses(model, x, ts):
    if ts is None:
        t = torch.rand(len(x), 1, device=x.device).clamp(.01, .99)
    else:
        t = shared_time(x, ts)
    eps = torch.randn_like(x)
    xt = t*x + (1-t)*eps
    if ts is None:
        v = (model(xt, t) - xt) / (1-t)
        loss = (v - (x-eps)).square().mean()
        return loss, loss.detach().view(1)

    # 全局解码器权重冻结，但梯度仍需通过解码器传回每个专家。
    h = model.autoencoder.encode(xt, t)
    out, gate = model.moe.expert_outputs(h)
    decoded = model.autoencoder.decode(out.flatten(0, 1)).view(len(x), gate.shape[1], -1)
    v = (decoded - xt[:, None, :]) / (1-t[:, None, :])
    error = (v - (x-eps)[:, None, :]).square().mean(-1)
    main = (gate * error).sum(-1).mean()
    balance, sharp = model.moe.compute_gate_loss(gate)
    return main + .01*balance + .01*sharp, torch.stack((main, balance, sharp)).detach()


def fit(ds, model, epochs, seed, ts=None):
    model.train()
    if ts is not None:
        model.autoencoder.requires_grad_(False).eval()
    cuda = ds.device.type == 'cuda'
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=.001, capturable=cuda, fused=cuda)
    loader = ds.batches(BATCH, seed)
    history = []
    static = torch.empty(BATCH, ds.width, device=ds.device)

    def step():
        opt.zero_grad(set_to_none=True)
        loss, parts = losses(model, static, ts)
        loss.backward()
        opt.step()
        return parts

    # 首轮预热，后续在 CUDA Graph 中同时执行随机采样、前反向和 Adam 更新。
    stream = torch.cuda.Stream(device=ds.device) if cuda else None
    if cuda:
        graph = torch.cuda.CUDAGraph()
        stream.wait_stream(torch.cuda.current_stream(ds.device))
    with torch.cuda.stream(stream):
        for epoch in range(epochs):
            acc = torch.zeros(1 if ts is None else 3, device=ds.device)
            if cuda and epoch == 1:
                with torch.cuda.graph(graph, stream=stream):
                    captured = step()
            for _ in range(STEPS):
                static.copy_(next(loader))
                if cuda and epoch:
                    graph.replay()
                    acc += captured
                else:
                    acc += step()
            if not torch.isfinite(acc).all():
                raise RuntimeError(f'Nonfinite loss at epoch {epoch+1}')
            history.append((acc / STEPS).tolist())
            if epoch == 0 or (epoch+1) % 100 == 0:
                print('P1' if ts is None else 'P2', epoch+1,
                      *[round(v, 6) for v in history[-1]], flush=True)
    if cuda:
        torch.cuda.current_stream(ds.device).wait_stream(stream)
    return history
