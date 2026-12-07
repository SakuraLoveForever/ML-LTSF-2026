from torch import nn

from models.DLinear_A import Model as DLinearA
from models.DLinear_B import ChannelMix


class Model(DLinearA):
    """Apply gated channel mixing before A restores the forecast scale."""

    def __init__(self, configs):
        super().__init__(configs)
        self.channel_mix = (
            ChannelMix(self.channels) if getattr(configs, 'use_chmix', True) else nn.Identity()
        )

    def _mix_forecast(self, forecast):
        return self.channel_mix(forecast)
