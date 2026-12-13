"""多变量、单节点的时间卷积去噪器。"""

import torch
from torch import nn
from torch.nn import functional as F


class TemporalNet(nn.Module):
    """只沿 24 个时间位置卷积，无跳接。每个节点共享同一组参数。"""

    def __init__(self, channels):
        super().__init__()
        self.C = channels
        self.time_embed = nn.Sequential(nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, 32))
        self.first = nn.Conv1d(channels, 32, 4, 2, 1)
        self.encoder = nn.Sequential(
            nn.ReLU(), nn.Conv1d(32, 64, 4, 2, 1),
            nn.ReLU(), nn.Conv1d(64, 64, 4, 2, 1),
            nn.ReLU(), nn.Flatten(), nn.Linear(192, 64),
        )
        self.decoder = nn.Sequential(
            nn.Linear(64, 192), nn.Unflatten(1, (64, 3)),
            nn.ConvTranspose1d(64, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose1d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose1d(32, channels, 4, 2, 1),
        )

    def encode(self, x, t):
        fields = x.reshape(-1, 24, self.C).transpose(1, 2).contiguous()
        return self.encoder(self.first(fields) + self.time_embed(t).unsqueeze(-1))

    def decode(self, h):
        return self.decoder(h).transpose(1, 2).flatten(1)

    def forward(self, x, t):
        return self.decode(self.encode(x, t))

    @torch.no_grad()
    def folded_decode(self):
        """冻结 D 后加速训练与重建。将相邻线性层合并为矩阵，保留两处 ReLU。"""
        fc, reshape, up1, _, up2, _, up3 = self.decoder

        def linear(x, layer):
            return F.conv_transpose1d(x, layer.weight, stride=layer.stride, padding=layer.padding)

        w1 = linear(reshape(fc.weight.T), up1).flatten(1)
        b1 = self.decoder[:3](fc.weight.new_zeros(1, fc.in_features)).flatten(1)
        # 两个中间尺度为 64 × 6 和 32 × 12，对单位基作转置卷积得到线性算子。
        eye = torch.eye(w1.size(1), device=w1.device, dtype=w1.dtype)
        w2 = linear(eye.view(-1, 64, 6), up2).flatten(1)
        b2 = up2.bias.repeat_interleave(12)
        w3 = linear(eye.view(-1, 32, 12), up3).transpose(1, 2).flatten(1)
        b3 = up3.bias.repeat(24)

        def decode(h):
            x = torch.addmm(b1, h, w1).relu()
            x = torch.addmm(b2, x, w2).relu()
            return torch.addmm(b3, x, w3)

        return decode
