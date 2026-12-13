"""多变量、单节点的时间卷积去噪器。"""

from torch import nn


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
