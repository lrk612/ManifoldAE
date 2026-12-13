"""全连接去噪器，以及全连接和卷积版本共用的专家与门控。"""

import math

import torch
import torch.nn as nn


class BottleneckNet(nn.Module):
    def __init__(self, input_dim, bottleneck_dim=64, hidden_dim=256, time_embed_dim=16):
        super().__init__()
        # 时间编码
        self.time_embed = nn.Sequential(
            nn.Linear(1, time_embed_dim),
            nn.ReLU(),
        )

        # 编码器
        self.encoder = nn.Sequential(
            nn.Linear(input_dim + time_embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, bottleneck_dim),
        )

        # 解码器
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x, t):
        return self.decode(self.encode(x, t))

    def encode(self, x, t):
        return self.encoder(torch.cat([x, self.time_embed(t)], dim=-1))

    def decode(self, latent):
        return self.decoder(latent)


class ManifoldRouter(nn.Module):
    def __init__(self, bottleneck_dim, n_experts, attn_dim=64):
        super().__init__()
        self.scale = 1.0 / math.sqrt(attn_dim)

        # Gate 仅根据 h 计算 query，每个专家学习一个 key。
        self.query_net = nn.Sequential(
            nn.Linear(bottleneck_dim, attn_dim),
            nn.ReLU(),
            nn.Linear(attn_dim, attn_dim)
        )

        self.expert_embeddings = nn.Parameter(torch.randn(n_experts, attn_dim))

    def forward(self, global_feat):
        batch = len(global_feat)
        query = self.query_net(global_feat).unsqueeze(1)
        keys = self.expert_embeddings.unsqueeze(0).expand(batch, -1, -1)
        return (torch.bmm(query, keys.transpose(1, 2)) * self.scale).squeeze(1)


class ExpertAE(nn.Module):
    def __init__(self, bottleneck_dim, intrinsic_dim):
        super().__init__()
        # 每个专家用自己的 d 维局部坐标重建 h。
        self.encoder = nn.Sequential(
            nn.Linear(bottleneck_dim, 64),
            nn.ReLU(),
            nn.Linear(64, intrinsic_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(intrinsic_dim, 64),
            nn.ReLU(),
            nn.Linear(64, bottleneck_dim)
        )

    def forward(self, x):
        z = self.encoder(x)
        out = self.decoder(z)
        return out, z


def decode_soft(decode, features, gate):
    """先分别解码每个专家，再在观测空间按路由概率加权。"""
    def mix(f, w):
        y = decode(f.flatten(0, 1)).unflatten(0, w.shape)
        return (y * w.unsqueeze(-1)).sum(1)

    # 大批次按样本分块，每块先汇总专家，避免保留完整的逐专家观测。
    size = max(1, 32768 // features.shape[1])
    if len(features) <= size:
        return mix(features, gate)
    return torch.cat([mix(f, w) for f, w in zip(features.split(size), gate.split(size))])


class MoE_AE(nn.Module):
    def __init__(self, bottleneck_dim=64, intrinsic_dim=2, n_experts=4):
        super().__init__()
        self.experts = nn.ModuleList([
            ExpertAE(bottleneck_dim=bottleneck_dim, intrinsic_dim=intrinsic_dim)
            for _ in range(n_experts)
        ])
        self.n_experts = n_experts

        self.gate = ManifoldRouter(bottleneck_dim, n_experts)

    def compute_gate_loss(self, gate_weights):
        # 负的整体熵鼓励均衡，逐样本熵鼓励明确的路由。
        mean_usage = gate_weights.mean(dim=0)
        balance = torch.sum(mean_usage * torch.log(mean_usage + 1e-8))
        sharpness = -torch.sum(gate_weights * torch.log(gate_weights + 1e-8), dim=-1).mean()
        return balance, sharpness

    def expert_outputs(self, h):
        outputs = torch.stack([expert(h)[0] for expert in self.experts], dim=1)
        return outputs, self.gate(h).softmax(dim=-1)

    def forward(self, x, hard=False, decode=None):
        if not hard and decode is None:
            raise ValueError("Soft inference requires a decoder. Use expert_outputs(h) for hidden states.")
        outputs, weights = self.expert_outputs(x)
        if not hard:
            return decode_soft(decode, outputs, weights), weights.unsqueeze(-1)
        weights = nn.functional.one_hot(weights.argmax(-1), self.n_experts).to(outputs.dtype)
        weights = weights.unsqueeze(-1)
        selected = (weights * outputs).sum(dim=1)
        return (decode(selected) if decode is not None else selected), weights


class MoE_BottleneckNet(nn.Module):
    def __init__(self, input_dim, bottleneck_dim=64, time_embed_dim=16, intrinsic_dim=2, n_experts=4):
        super().__init__()
        self.moe = MoE_AE(bottleneck_dim=bottleneck_dim, intrinsic_dim=intrinsic_dim, n_experts=n_experts)
        self.autoencoder = BottleneckNet(input_dim=input_dim, bottleneck_dim=bottleneck_dim, time_embed_dim=time_embed_dim)

    def forward(self, x, t, hard=False):
        h = self.autoencoder.encode(x, t)
        return self.moe(h, hard=hard, decode=self.autoencoder.decode)
