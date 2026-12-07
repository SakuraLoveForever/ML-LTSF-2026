import torch
from torch import nn


class RevIN(nn.Module):
    """Normalize each channel using the statistics of its input window."""

    def __init__(self, channels, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def normalize(self, history):
        detached = history.detach()
        mean = detached.mean(dim=1, keepdim=True)
        scale = (detached.var(dim=1, keepdim=True, unbiased=False) + self.eps).sqrt()
        normalized = (history - mean) / scale
        return normalized * self.weight + self.bias, mean, scale

    def denormalize(self, forecast, mean, scale):
        normalized = (forecast - self.bias) / (self.weight + self.eps ** 2)
        return normalized * scale + mean
