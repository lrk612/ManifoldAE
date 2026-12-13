"""Check noisy routing and calibration against explicit per-expert predictions."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1] / 'experiments/atlas'
with patch.object(sys, 'path', [str(ATLAS), *sys.path]):
    from core.model import MoE_BottleneckNet
    from cycle_gate import CleanGate
    from evidence import Calibrated, Evidence
    from noise import NoiseEncoder, fit, posterior


class EvidenceChecks(unittest.TestCase):
    def setUp(self):
        rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng)
        torch.manual_seed(1)
        self.x = torch.linspace(-1., 1., 33)[:, None]
        self.model = MoE_BottleneckNet(1, intrinsic_dim=1, n_experts=2)
        self.model.moe.gate = nn.Linear(64, 2)
        self.model.eval().requires_grad_(False)
        self.model.autoencoder.encode = lambda x, t: nn.functional.pad(x, (0, 63))
        self.model.autoencoder.decode = lambda h: h[:, :1].square()
        # Constant experts and prior isolate the gradient through re-encoding.
        self.model.moe.gate.weight.zero_()
        self.model.moe.gate.bias.copy_(torch.tensor([.5, 0.]))
        for expert, value in zip(self.model.moe.experts, [-.5, 1.]):
            expert.decoder[-1].weight.zero_()
            expert.decoder[-1].bias.fill_(value)
        self.adapter = NoiseEncoder(1, width=8)
        self.routing = Evidence(self.model.autoencoder, self.x, seed=1)

    def test_decode_before_mixing_and_hard_selection(self):
        t = torch.tensor([[.01], [.35], [.6], [.99]])
        x = torch.tensor([[.3], [-.2], [.8], [.99]])
        h = self.model.autoencoder.encode(x, t)
        prior = self.model.moe.gate(h).softmax(1)
        y = torch.tensor([.25, 1.]).expand(len(x), 2)
        for routing in (None, self.routing):
            net = Calibrated(self.model, self.adapter, routing)
            g = prior if routing is None else routing(h, t, y[..., None], prior)
            soft, weights = net(x, t)
            torch.testing.assert_close(weights[..., 0], g)
            torch.testing.assert_close(soft, (g*y).sum(1, keepdim=True))
            wrong = (g @ torch.tensor([-.5, 1.])).square()
            self.assertFalse(torch.allclose(soft[:, 0], wrong))
            hard, weights = net(x, t, hard=True)
            top = nn.functional.one_hot(g.argmax(1), 2).float()
            torch.testing.assert_close(weights[..., 0], top)
            torch.testing.assert_close(hard, (top*y).sum(1, keepdim=True))

    @torch.no_grad()
    def test_clean_endpoint(self):
        t = torch.full_like(self.x, .99)
        h = self.model.autoencoder.encode(t*self.x, t)
        radius = (h-h.mean(0)).square().sum(1).mean().sqrt()
        ref = CleanGate(self.model, radius, 'bounded')(h).softmax(1)
        self.adapter.net[-1].bias.fill_(1.)
        net = Calibrated(self.model, self.adapter, self.routing)
        self.assertTrue(torch.equal(net.autoencoder.encode(t*self.x, t), h))
        torch.testing.assert_close(net(t*self.x, t)[1][..., 0], ref, atol=1e-4, rtol=1e-4)

    def test_calibration_gradient(self):
        first = []

        def route(h, t, y, prior):
            g = self.routing(h, t, y, prior)
            if not first:
                g.retain_grad()
                first.append((h.detach(), t, y.detach(), g))
            return g

        cfg = SimpleNamespace(steps=6, batch=16, sample_target=False)
        fit(self.model, self.adapter, self.x, 0., cfg, routing=route)
        self.assertGreater(self.adapter.net[-1].weight.abs().max().item(), 0.)
        # At initialization the adapter is zero, so h[:, :1] is the noisy input.
        h, t, y, g = first[0]
        target = posterior(h[:, :1], t, self.x, self.x.square().sum(-1))
        pred = (g.detach()*y[..., 0]).sum(1, keepdim=True)
        grad = .5*(y[..., 0]-target).square() + (pred-target)*y[..., 0]
        scale = (self.x-self.x.mean()).square().mean()
        torch.testing.assert_close(g.grad, grad/((1.-t).square()*scale*cfg.batch))


if __name__ == '__main__':
    unittest.main()
