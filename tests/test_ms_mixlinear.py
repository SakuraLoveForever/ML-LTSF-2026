import unittest
from importlib import import_module
from importlib.util import find_spec
from types import SimpleNamespace

import torch

from models import DLinear, DLinear_A, DLinear_B


class MSMixLinearTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2021)
        self.config = SimpleNamespace(
            seq_len=32, pred_len=6, enc_in=3, individual=False,
            use_revin=1, use_multiscale=1, use_freq_filter=1, use_chmix=1,
        )
        self.history = torch.randn(2, 32, 3)

    def combined(self):
        name = 'models.MS_MixLinear'
        self.assertIsNotNone(find_spec(name), 'Missing combined model')
        return import_module(name).Model(self.config)

    def test_zero_gate_and_disabled_b_preserve_a(self):
        a = DLinear_A.Model(self.config)
        combined = self.combined()
        combined.load_state_dict(a.state_dict(), strict=False)
        expected = a(self.history)
        torch.testing.assert_close(combined(self.history), expected, rtol=0, atol=0)

        self.config.use_chmix = 0
        no_b = self.combined()
        no_b.load_state_dict(a.state_dict())
        torch.testing.assert_close(no_b(self.history), expected, rtol=0, atol=0)

    def test_disabling_a_recovers_b_and_all_off_recovers_dlinear(self):
        self.config.use_revin = self.config.use_multiscale = self.config.use_freq_filter = 0
        b = DLinear_B.Model(self.config)
        with torch.no_grad():
            b.channel_mix.gate.fill_(0.5)
        b_only = self.combined()
        b_only.load_state_dict(b.state_dict())
        torch.testing.assert_close(b_only(self.history), b(self.history), rtol=0, atol=0)

        self.config.use_chmix = 0
        dlinear = DLinear.Model(self.config)
        all_off = self.combined()
        all_off.load_state_dict(dlinear.state_dict())
        torch.testing.assert_close(all_off(self.history), dlinear(self.history), rtol=0, atol=0)

    def test_mixer_residual_is_scaled_by_revin(self):
        model = self.combined()
        with torch.no_grad():
            model.Linear_Seasonal.weight.zero_()
            model.Linear_Seasonal.bias.zero_()
            model.Linear_Trend.weight.zero_()
            model.Linear_Trend.bias.zero_()
            model.channel_mix.projection[-1].weight.zero_()
            model.channel_mix.projection[-1].bias.fill_(2.0)
            model.channel_mix.gate.fill_(torch.atanh(torch.tensor(0.5)).item())
        history = torch.tensor([10.0, 20.0, 40.0]).expand(2, 32, 3)
        expected = torch.tensor([10.0, 20.0, 40.0]) + 1e-5 ** 0.5
        torch.testing.assert_close(model(history), expected.expand(2, 6, 3))

    def test_a_and_b_have_finite_gradients_together(self):
        model = self.combined()
        with torch.no_grad():
            model.channel_mix.gate.fill_(0.5)
        model(self.history).square().mean().backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
