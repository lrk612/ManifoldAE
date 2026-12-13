"""在 GPU 上把各专家的同一层堆叠，训练结束再写回普通专家权重。"""

import torch
from torch import nn


class PackedExperts(nn.Module):
    def __init__(self, experts):
        super().__init__()
        layers = [(e.encoder[0], e.encoder[2], e.decoder[0], e.decoder[2]) for e in experts]
        self.layers = list(zip(*layers))
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        for group in self.layers:
            weight = torch.stack([layer.weight.detach() for layer in group])
            bias = torch.stack([layer.bias.detach() for layer in group])
            self.weights.append(nn.Parameter(weight.transpose(1, 2).contiguous()))
            self.biases.append(nn.Parameter(bias.unsqueeze(1)))

    def forward(self, h):
        x = h.unsqueeze(0).expand(len(self.layers[0]), -1, -1)
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            x = torch.baddbmm(b, x, w)
            if i in (0, 2):
                x = x.relu()
        return x.transpose(0, 1).contiguous()

    @torch.no_grad()
    def export(self):
        for group, w, b in zip(self.layers, self.weights, self.biases):
            for k, layer in enumerate(group):
                layer.weight.copy_(w[k].T)
                layer.bias.copy_(b[k, 0])
