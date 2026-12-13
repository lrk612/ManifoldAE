"""按统一初始噪声及完整测试集计分。保留单独训练 K1 和事后固定专家的区别。"""
import torch

from pde.evaluate import SAMPLES, generation_distance, sample
from timeseries.evaluate import decode


@torch.no_grad()
def compare(ds, base, model, ts):
    # 三种输出顺序分别为全局去噪器、Soft、Top1。
    n = len(ds.test)
    device = ds.device
    m = model.moe.n_experts
    precision = torch.float64 if n > 2**24 else torch.float32
    ranks = torch.linspace(0, n - 1, SAMPLES, dtype=precision, device=device).long()
    target = ds.from_ranks(ds.test, ranks.cpu().numpy())
    noise = torch.randn(target.shape, generator=torch.Generator().manual_seed(20261129)).to(device)
    w1 = []
    for hard in (None, False, True):
        gen, _ = sample(base if hard is None else model, noise, None if hard is None else ts, hard)
        w1.append(generation_distance(target, gen))

    # 累加每个分量的误差，再区分当前值和全窗口。
    count = 0
    hist = torch.zeros(m, dtype=torch.long, device=device)
    error = torch.zeros(3, ds.width, dtype=torch.float64, device=device)
    for _, x in ds.stream(ds.test, 8192 if ds.name == 'camel' else 2048):
        y, gate = decode(x, base, model)
        hist.scatter_add_(0, gate.argmax(1), torch.ones(len(x), dtype=torch.long, device=device))
        error += (y - x).square().sum(1, dtype=torch.float64)
        count += len(x)
    if count != n or not torch.isfinite(error).all() or hist.sum() != n:
        raise ValueError('Incomplete or invalid test predictions')
    end = (error[:, : ds.C].mean(1) / n).sqrt().tolist()
    full = (error.mean(1) / n).sqrt().tolist()
    return dict(w1=w1, end=end, full=full, share=hist.max().item() / n)


@torch.no_grad()
def routing(ds, model):
    """ETT 上分别测正常路由、固定专家、保持边际占比的随机置换与逐帧最优。"""
    stats = {}
    base = model.autoencoder
    for split, ids in [('train', ds.train), ('test', ds.test)]:
        x = ds.get(ids)
        t = x.new_full((len(x), 1), 0.99)
        z, g = model.moe.expert_outputs(base.encode(0.99 * x, t))
        y = base.decode(z.flatten(0, 1)).view(len(x), g.shape[1], -1)
        err = (y - x[:, None]).square().mean(-1).double()
        pick = g.argmax(1)
        p = pick.bincount(minlength=g.shape[1]).double() / len(x)
        routed = err.gather(1, pick[:, None]).mean().sqrt().item()
        if split == 'train':
            train_choice = err.mean(0).argmin()
            train_share = p
            stats.update(train_share=p.max().item(), train_hard=routed)
        else:
            fixed = err.mean(0)
            oracle = err.min(1)
            stats.update(
                test_share=p.max().item(),
                n_selected=int((p > 0).sum()),
                n_above_5pct=int((p >= 0.05).sum()),
                hard=routed,
                fixed=fixed.min().sqrt().item(),
                oracle=oracle.values.mean().sqrt().item(),
                shuffled=(p * fixed).sum().sqrt().item(),
                fixed_on_train=fixed[train_choice].sqrt().item(),
                oracle_match=(pick == oracle.indices).double().mean().item(),
                confidence=g.max(1).values.mean().item(),
                switches=int((pick[1:] != pick[:-1]).sum()),
                train_at_test_expert=train_share[p.argmax()].item(),
            )
    return stats
