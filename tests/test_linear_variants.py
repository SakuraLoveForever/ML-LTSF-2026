import unittest
from importlib import import_module
from importlib.util import find_spec
from types import SimpleNamespace

import torch

from models.DLinear import Model as DLinear


class LinearVariantsTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2021)
        self.config = SimpleNamespace(
            seq_len=32, pred_len=6, enc_in=3, individual=False,
            use_chmix=True, dropout=0.0,
        )
        self.history = torch.randn(2, 32, 3)

    def model(self, name):
        module = f"models.{name}"
        self.assertIsNotNone(find_spec(module), f"Missing model {name}")
        return import_module(module).Model(self.config)

    def test_zero_gate_and_disabled_mixer_reproduce_dlinear(self):
        for individual in (False, True):
            with self.subTest(individual=individual):
                self.config.individual = individual
                self.config.use_chmix = True
                baseline = DLinear(self.config)
                enabled = self.model("DLinear_B")
                enabled.load_state_dict(baseline.state_dict(), strict=False)
                expected = baseline(self.history)
                torch.testing.assert_close(enabled(self.history), expected, rtol=0, atol=0)

                mixer = enabled.channel_mix
                with torch.no_grad():
                    mixer.gate.fill_(1.0)
                    mixer.projection[-1].bias.fill_(2.0)
                self.assertFalse(torch.allclose(enabled(self.history), expected))

                self.config.use_chmix = False
                disabled = self.model("DLinear_B")
                disabled.load_state_dict(enabled.state_dict())
                torch.testing.assert_close(disabled(self.history), expected, rtol=0, atol=0)

    def test_gate_and_mixer_receive_gradients_in_sequence(self):
        model = self.model("DLinear_B")
        mixer = model.channel_mix
        model(self.history).square().mean().backward()
        self.assertTrue(torch.any(mixer.gate.grad != 0))
        self.assertTrue(torch.all(mixer.projection[0].weight.grad == 0))

        model.zero_grad()
        with torch.no_grad():
            mixer.gate.fill_(0.5)
        model(self.history).square().mean().backward()
        self.assertTrue(torch.any(mixer.projection[0].weight.grad != 0))

    def test_rlinear_zero_projection_restores_history_mean(self):
        model = self.model("RLinear")
        with torch.no_grad():
            model.Linear.weight.zero_()
            model.Linear.bias.zero_()
        history = torch.tensor([1.0, 3.0, 5.0]).expand(2, 32, 3)
        expected = torch.tensor([1.0, 3.0, 5.0]).expand(2, 6, 3)
        torch.testing.assert_close(model(history), expected)

    def test_rlinear_predicts_each_channel_and_backpropagates(self):
        for individual in (False, True):
            with self.subTest(individual=individual):
                self.config.individual = individual
                model = self.model("RLinear")
                offset = torch.tensor([7.0, -3.0, 0.0])
                result = model(self.history)
                self.assertEqual(result.shape, (2, 6, 3))
                torch.testing.assert_close(model(self.history + offset), result + offset)

                result.square().mean().backward()
                for parameter in model.parameters():
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all())
