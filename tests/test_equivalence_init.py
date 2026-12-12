"""Verify that the model families merged by the benchmark de-duplication are
bit-identical under a fixed seed, including their random initialization.

scripts/run_benchmark.py merges runs whose *effective* configuration matches:
    DLinear        == MS_MixLinear(use_revin=0, use_multiscale=0, use_freq_filter=0, use_chmix=0)
    DLinear_A      == MS_MixLinear(use_revin=1, use_multiscale=1, use_freq_filter=1, use_chmix=0)
    DLinear_B      == MS_MixLinear(use_revin=0, use_multiscale=0, use_freq_filter=0, use_chmix=1)

tests/test_ms_mixlinear.py already proves the *forward* equivalence after the
weights are copied across.  That is not enough for the benchmark driver: the
driver merges whole runs, so the two variants must also draw the same random
numbers in the same order.  This test pins that down.

Run:
    python -m unittest tests.test_equivalence_init -v
"""

import unittest
from importlib import import_module
from types import SimpleNamespace

import torch

from models import DLinear, DLinear_A, DLinear_B

MS_MixLinear = import_module('models.MS_MixLinear')


def make_config(**overrides):
    config = SimpleNamespace(
        seq_len=336, pred_len=96, enc_in=7, individual=False,
        use_revin=1, use_multiscale=1, use_freq_filter=1, use_chmix=1,
        moving_avg=25, ms_kernels='13,25,49', freq_cutoff_ratio=0.5, dropout=0.0,
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def state_of(module, config):
    torch.manual_seed(2021)
    model = module.Model(config)
    return {key: value.clone() for key, value in model.state_dict().items()}


def assert_identical(testcase, left, right, label):
    testcase.assertEqual(set(left), set(right), label + ": parameter names differ")
    for key in left:
        testcase.assertTrue(
            torch.equal(left[key], right[key]),
            "{}: parameter '{}' differs".format(label, key))


class EquivalenceInitTest(unittest.TestCase):
    def test_dlinear_equals_fully_disabled_msmixlinear(self):
        config = make_config(use_revin=0, use_multiscale=0, use_freq_filter=0,
                             use_chmix=0)
        assert_identical(self, state_of(DLinear, config),
                         state_of(MS_MixLinear, config),
                         'DLinear vs MS_MixLinear(all off)')

    def test_dlinear_a_equals_msmixlinear_without_channel_mixer(self):
        config = make_config(use_revin=1, use_multiscale=1, use_freq_filter=1,
                             use_chmix=0)
        assert_identical(self, state_of(DLinear_A, config),
                         state_of(MS_MixLinear, config),
                         'DLinear_A vs MS_MixLinear(chmix=0)')

    def test_dlinear_b_equals_msmixlinear_with_only_channel_mixer(self):
        config = make_config(use_revin=0, use_multiscale=0, use_freq_filter=0,
                             use_chmix=1)
        assert_identical(self, state_of(DLinear_B, config),
                         state_of(MS_MixLinear, config),
                         'DLinear_B vs MS_MixLinear(chmix=1)')

    def test_forward_outputs_match_for_each_merged_pair(self):
        torch.manual_seed(2021)
        history = torch.randn(2, 336, 7)
        pairs = [
            ('DLinear', DLinear, MS_MixLinear, dict(use_revin=0, use_multiscale=0,
                                                   use_freq_filter=0, use_chmix=0)),
            ('DLinear_A', DLinear_A, MS_MixLinear, dict(use_revin=1, use_multiscale=1,
                                                       use_freq_filter=1, use_chmix=0)),
            ('DLinear_B', DLinear_B, MS_MixLinear, dict(use_revin=0, use_multiscale=0,
                                                       use_freq_filter=0, use_chmix=1)),
        ]
        for label, left_module, right_module, flags in pairs:
            config = make_config(**flags)
            torch.manual_seed(2021)
            left = left_module.Model(config)
            torch.manual_seed(2021)
            right = right_module.Model(config)
            with torch.no_grad():
                left_out = left(history)
                right_out = right(history)
            self.assertTrue(torch.equal(left_out, right_out), label)


if __name__ == '__main__':
    unittest.main()
