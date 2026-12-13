"""冻结同一全局去噪器，仅改变专家数量、宽度、坐标维度和初始化。"""

import os
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "out"
LOG = Path(os.environ.get("MANIFOLDAE_LOG", ROOT / "log"))
sys.path.insert(0, str(ROOT))

from core.model import MoE_BottleneckNet
from core.phase2 import train
from core.run import save_state
from manifolds.run import SYSTEMS, prepare

torch.set_num_threads(2)
OUT.mkdir(exist_ok=True)


def variants():
    for name in ["circle", "sphere", "torus", "klein", "mobius"]:
        d = SYSTEMS[name][0]
        for seed in range(1, 4 if name == "circle" else 2):
            yield name, 1, d, 64, seed
            yield name, 2 * d, d, 64, seed
            if name == "circle":
                yield name, 1, 1, 192, seed
    for k in [1, 2]:
        yield "circle", k, 2, 64, 1


def net(d, k, width=64):
    model = MoE_BottleneckNet(64, 64, intrinsic_dim=d, n_experts=k)
    if width != 64:
        assert k == 1
        expert = model.moe.experts[0]
        expert.encoder = nn.Sequential(nn.Linear(64, width), nn.ReLU(), nn.Linear(width, d))
        expert.decoder = nn.Sequential(nn.Linear(d, width), nn.ReLU(), nn.Linear(width, 64))
        model.moe.gate.requires_grad_(False)
    return model


def folder(name):
    return LOG / name / "x64_z64" / "seed1"


def path(name, k, d, width, seed):
    standard = SYSTEMS[name][0]
    if seed == 1 and d == standard and k == 2 * d:
        return folder(name) / "MoE" / "model.pth"
    tag = "w" if width != 64 else f"D{d}" if d != standard else ""
    return OUT / f"{name}_K{k}{tag}_s{seed}.pth"


def base(name):
    return torch.load(folder(name) / "model.pth", map_location="cpu", weights_only=True)


def fit(name, k, d, width, seed):
    dest = path(name, k, d, width, seed)
    if dest.is_file():
        return
    if dest.parent != OUT:
        raise FileNotFoundError(f"Missing reference weights: {dest}. Run the manifold experiment first.")
    torch.manual_seed(1)
    _, x, _, ts, _ = prepare(name, 1)
    # 模拟原始 K=2d 模型的初始化，记录进入训练前的批次采样状态。
    torch.manual_seed(1)
    dim = SYSTEMS[name][0]
    net(dim, 2 * dim)
    state = torch.get_rng_state()
    torch.manual_seed(seed)
    model = net(d, k, width).cuda()
    weights = base(name)
    model.autoencoder.load_state_dict(weights)
    torch.manual_seed(1)
    torch.set_rng_state(state)
    print("TRAIN", dest.name, "steps per epoch", (len(x) + 255) // 256, flush=True)
    train(x, model, n_epochs=1000, batch_size=256, lr=1e-3, t_speciation=ts)
    assert all(torch.equal(p.cpu(), weights[n]) for n, p in model.autoencoder.state_dict().items())
    save_state(dest, model.state_dict())


if __name__ == "__main__":
    for config in variants():
        fit(*config)
