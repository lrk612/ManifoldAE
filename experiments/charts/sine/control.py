"""Analytic positive & negative controls in the 24-step time series representation."""

from pathlib import Path
import sys
import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[2]))
from core.model import BottleneckNet, MoE_BottleneckNet, decode_soft
from timeseries.train import fit, PHASE1_EPOCHS, PHASE2_EPOCHS
from timeseries.series import Series
from timeseries.dimension import geometry


class Windows(Series):
    def __init__(self, end):
        self.width, self.C, self.M = 24, 1, 24
        self.device = torch.device('cuda')
        self.train = torch.arange(8192, device=self.device)
        self.values = wave(np.random.default_rng(1).uniform(0, end, len(self.train)))

    def get(self, ids):
        return self.values[ids]

    def stream(self, part, size):
        for ids in part.split(size):
            yield None, self.get(ids)


def wave(theta):
    # Every window covers one period, with mean 0 and variance 1 at every phase.
    return torch.tensor(
        np.sqrt(2) * np.sin(theta[:, None] - np.arange(24) * np.pi / 12), dtype=torch.float32, device='cuda'
    )


def train(ds, net, path, ts=None):
    if not path.exists():
        torch.manual_seed(1)
        fit(ds, net, PHASE1_EPOCHS if ts is None else PHASE2_EPOCHS, 1, ts)
        torch.save(net.state_dict(), path.with_suffix('.tmp'))
        path.with_suffix('.tmp').replace(path)
    net.load_state_dict(torch.load(path, weights_only=True))
    return net.eval()


@torch.no_grad()
def score(name, net, theta, seed, k, folder):
    xs = wave(theta)
    t = xs.new_full((len(xs), 1), 0.99)
    h = net.autoencoder.encode(0.99 * xs, t)
    outputs, g = net.moe.expert_outputs(h)
    top = g.argmax(1)
    z = torch.cat([e.encoder(h) for e in net.moe.experts], 1)
    hard = net.autoencoder.decode(outputs[torch.arange(len(xs)), top])
    soft = decode_soft(net.autoencoder.decode, outputs, g)
    err = (hard - xs).square().mean(1).sqrt()
    ids = top.cpu().numpy()
    vals = z[torch.arange(len(xs)), top].cpu().numpy()
    print(
        'SINE',
        name,
        seed,
        k,
        'share',
        np.bincount(ids, minlength=k) / len(ids),
        'full',
        err.square().mean().sqrt().item(),
        'worst',
        err.max().item(),
        'end',
        (hard[:, 0] - xs[:, 0]).square().mean().sqrt().item(),
        'soft',
        (soft - xs).square().mean().sqrt().item(),
    )
    np.savez_compressed(
        folder / f'score_k{k}_s{seed}.npz', z=vals, top=ids.astype('i1'), err=err.cpu().numpy()
    )


if __name__ == '__main__':
    torch.set_num_threads(1)
    name = sys.argv[1]
    assert name in ('closed', 'open')
    closed = name == 'closed'
    end = (2 if closed else 1.5) * np.pi
    folder = here / "out" / name
    folder.mkdir(parents=True, exist_ok=True)
    ds = Windows(end)
    d, ts, *_ = geometry(ds, folder)
    assert d == 1
    torch.manual_seed(1)
    base = train(ds, BottleneckNet(24).cuda(), folder / 'base.pth')
    theta = np.linspace(0, end, 65536, endpoint=not closed)
    for spec in sys.argv[2:]:
        k, seed = map(int, spec.split('/'))
        torch.manual_seed(seed)
        net = MoE_BottleneckNet(24, intrinsic_dim=d, n_experts=k).cuda()
        net.autoencoder.load_state_dict(base.state_dict())
        if k == 1:
            net.moe.gate.requires_grad_(False)
        net = train(ds, net, folder / f'k{k}_s{seed}.pth', ts)
        assert all(torch.equal(p, q) for p, q in zip(base.parameters(), net.autoencoder.parameters()))
        score(name, net, theta, seed, k, folder)
