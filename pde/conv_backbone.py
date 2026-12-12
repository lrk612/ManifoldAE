"""Multiscale field autoencoder with a vector bottleneck."""

from math import prod

import torch
from torch import nn

from core.model import MoE_AE


class SpatialBottleneckNet(nn.Module):
    """Reshape flattened native fields at the boundary of the existing pipeline."""

    def __init__(self, field_shape, bottleneck_dim=64):
        super().__init__()
        self.field_shape = tuple(field_shape)
        channels, height, width = self.field_shape
        widths = (channels, 8, 16, 24, 32)
        grids = [(height, width)]
        for _ in widths[1:]:
            grids.append(tuple(size // 2 for size in grids[-1]))
        if min(grids[-1]) == 0:
            raise ValueError('Each spatial dimension must support four stride-two stages')

        self.time_embed = nn.Sequential(nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, widths[1]))
        self.input_conv = nn.Conv2d(channels, widths[1], 4, stride=2, padding=1)
        encoder = []
        for input_channels, output_channels in zip(widths[1:-1], widths[2:]):
            encoder.extend((nn.Conv2d(input_channels, output_channels, 4, stride=2, padding=1),
                            nn.ReLU(inplace=True)))
        self.encoder = nn.Sequential(*encoder)
        self.deep_shape = (widths[-1], *grids[-1])
        self.to_bottleneck = nn.Linear(prod(self.deep_shape), bottleneck_dim)
        self.from_bottleneck = nn.Linear(bottleneck_dim, prod(self.deep_shape))

        decoder = []
        for level in range(len(widths) - 1, 0, -1):
            # Odd intermediate grids need one extra output point along that axis.
            output_padding = tuple(target - 2 * source
                                   for target, source in zip(grids[level - 1], grids[level]))
            decoder.append(nn.ConvTranspose2d(widths[level], widths[level - 1], 4, stride=2,
                                             padding=1, output_padding=output_padding))
            if level > 1:
                decoder.append(nn.ReLU(inplace=True))
        self.decoder = nn.Sequential(*decoder)
        self.to(memory_format=torch.channels_last)

    def encode(self, x, t):
        fields = x.reshape(-1, *self.field_shape).contiguous(memory_format=torch.channels_last)
        features = self.input_conv(fields) + self.time_embed(t)[:, :, None, None]
        return self.to_bottleneck(self.encoder(features.relu_()).flatten(1))

    def decode(self, h):
        features = self.from_bottleneck(h).reshape(-1, *self.deep_shape)
        features = features.contiguous(memory_format=torch.channels_last)
        return self.decoder(features).flatten(1)

    def forward(self, x, t):
        return self.decode(self.encode(x, t))


class SpatialMoEBottleneckNet(nn.Module):
    """Apply the shared mixture of experts at the field encoder's bottleneck."""

    def __init__(self, field_shape, bottleneck_dim=64, intrinsic_dim=1, n_experts=2):
        super().__init__()
        self.autoencoder = SpatialBottleneckNet(field_shape, bottleneck_dim)
        self.moe = MoE_AE(bottleneck_dim=bottleneck_dim, intrinsic_dim=intrinsic_dim, n_experts=n_experts)

    def forward(self, x, t, hard=False):
        h = self.autoencoder.encode(x, t)
        h_reconstructed, gate_weights = self.moe(h, hard=hard)
        return self.autoencoder.decode(h_reconstructed), gate_weights
