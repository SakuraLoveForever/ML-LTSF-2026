import torch
from torch import nn

from models.DLinear import Model as DLinear


class ChannelMix(nn.Module):
    """Apply gated channel mixing independently at each forecast step."""

    def __init__(self, channels):
        super().__init__()
        width = min(8, channels)
        self.projection = nn.Sequential(
            nn.Linear(channels, width),
            nn.GELU(),
            nn.Linear(width, channels),
        )
        self.gate = nn.Parameter(torch.zeros(channels))

    def forward(self, forecast):
        gate = self.gate.tanh().to(forecast.dtype)
        return forecast + gate * self.projection(forecast)


class Model(DLinear):
    def __init__(self, configs):
        super().__init__(configs)
        self.use_chmix = getattr(configs, 'use_chmix', True)
        self.channel_mix = ChannelMix(self.channels)

    def forward(self, x):
        forecast = super().forward(x)
        if self.use_chmix:
            return self.channel_mix(forecast)
        return forecast
