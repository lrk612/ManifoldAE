"""固定每轮更新次数，两阶段分别训练全局去噪器和低维专家。"""

import torch

from core import phase2
from .temporal import TemporalNet


PHASE1_EPOCHS, PHASE2_EPOCHS = 2000, 1000
STEPS, BATCH = 72, 256


def losses(model, x, ts):
    if ts is not None:
        return phase2.losses(model, x, ts)
    t = torch.rand(len(x), 1, device=x.device).clamp(.01, .99)
    eps = torch.randn_like(x)
    xt = t*x + (1-t)*eps
    v = (model(xt, t) - xt) / (1-t)
    loss = (v - (x-eps)).square().mean()
    return loss, loss.detach().view(1)


def fit(ds, model, epochs, seed, ts=None):
    cuda = ds.device.type == 'cuda'
    loader = ds.batches(BATCH, seed)
    if ts is not None:
        ae = model.autoencoder
        decode = ae.folded_decode() if cuda and isinstance(ae, TemporalNet) else None
        return phase2.fit_batches(model, loader, ts, epochs, STEPS, decode=decode)

    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=.001, capturable=cuda, fused=cuda)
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
            acc = torch.zeros(1, device=ds.device)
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
                print('P1', epoch+1,
                      *[round(v, 6) for v in history[-1]], flush=True)
    if cuda:
        torch.cuda.current_stream(ds.device).wait_stream(stream)
    return history
