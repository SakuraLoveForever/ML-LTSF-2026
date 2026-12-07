from torch import nn

from layers.RevIN import RevIN
from models.Linear import Model as Linear


class Model(Linear):
    """Apply the RLinear normalization and projection described by Li et al."""

    def __init__(self, configs):
        super().__init__(configs)
        self.revin = RevIN(self.channels)
        self.dropout = nn.Dropout(configs.dropout)

    def forward(self, x):
        normalized, mean, scale = self.revin.normalize(x)
        forecast = super().forward(self.dropout(normalized))
        return self.revin.denormalize(forecast, mean, scale)
