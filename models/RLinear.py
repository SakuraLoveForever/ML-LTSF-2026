from torch import nn

from layers.revin import RevIN
from models.Linear import Model as Linear


class Model(Linear):
    """Apply the RLinear normalization and projection described by Li et al."""

    def __init__(self, configs):
        super().__init__(configs)
        self.revin = RevIN(self.channels)
        self.dropout = nn.Dropout(configs.dropout)

    def forward(self, x):
        normalized = self.revin(x, mode='norm')
        forecast = super().forward(self.dropout(normalized))
        return self.revin(forecast, mode='denorm')

    def _load_from_state_dict(self, state_dict, prefix, *args):
        # Accept RLinear checkpoints created before unifying the RevIN layer.
        for name in ('weight', 'bias'):
            old_key = f'{prefix}revin.{name}'
            if old_key in state_dict:
                new_key = f'{prefix}revin.affine_{name}'
                state_dict.setdefault(new_key, state_dict.pop(old_key))
        super()._load_from_state_dict(state_dict, prefix, *args)
