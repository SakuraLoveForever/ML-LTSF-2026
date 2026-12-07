"""
Smoke & interface verification test for Task-3 (DLinear_A: RevIN + Multi-Scale Decomp + Frequency Denoise).
Verifies:
  1) Output shapes, parameter counts, and finite gradients across all ablation switch combinations.
  2) Exact numerical equivalence to official DLinear when all Task-3 modules are disabled (0/0/0).
  3) Both shared-weight (individual=False) and per-channel (individual=True) modes.
  4) Exp_Main registry integration.

Run from repo root:
    python test_task3_smoke.py
"""

from types import SimpleNamespace
import torch

from exp.exp_main import Exp_Main
from models import DLinear, DLinear_A


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def run_ablation_check():
    torch.manual_seed(2021)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    batch_size, seq_len, pred_len, channels = 16, 336, 96, 21
    x = torch.randn(batch_size, seq_len, channels, device=device)
    y_true = torch.randn(batch_size, pred_len, channels, device=device)
    criterion = torch.nn.MSELoss()

    base_cfg = SimpleNamespace(seq_len=seq_len, pred_len=pred_len, enc_in=channels, individual=False)
    base_model = DLinear.Model(base_cfg).to(device)
    print(f"[Baseline ] Official DLinear params: {count_params(base_model):,}")

    # Exact baseline recovery check when all switches are OFF (0/0/0)
    off_cfg = SimpleNamespace(
        seq_len=seq_len,
        pred_len=pred_len,
        enc_in=channels,
        individual=False,
        moving_avg=25,
        use_revin=0,
        use_multiscale=0,
        ms_kernels="13,25,49",
        use_freq_filter=0,
        freq_cutoff_ratio=0.5,
    )
    off_model = DLinear_A.Model(off_cfg).to(device)
    off_model.Linear_Seasonal.load_state_dict(base_model.Linear_Seasonal.state_dict())
    off_model.Linear_Trend.load_state_dict(base_model.Linear_Trend.state_dict())
    with torch.no_grad():
        max_diff = (off_model(x) - base_model(x)).abs().max().item()
    assert max_diff < 1e-6, f"Expected exact DLinear equivalence when 0/0/0, got max_diff={max_diff}"
    print(f"[PASS] Exact DLinear baseline recovery (0/0/0) max abs diff: {max_diff:.2e}")

    configs_to_test = [
        ("DLinear_A (0/0/0 = DLinear equiv)", 0, 0, 0, False),
        ("DLinear_A (+RevIN only)          ", 1, 0, 0, False),
        ("DLinear_A (+RevIN +MultiScale)   ", 1, 1, 0, False),
        ("DLinear_A (+RevIN +MS +FreqFilt) ", 1, 1, 1, False),
        ("DLinear_A (full, individual=True)", 1, 1, 1, True),
    ]

    for label, revin, ms, freq, indiv in configs_to_test:
        cfg = SimpleNamespace(
            seq_len=seq_len,
            pred_len=pred_len,
            enc_in=channels,
            individual=indiv,
            moving_avg=25,
            use_revin=revin,
            use_multiscale=ms,
            ms_kernels="13,25,49",
            use_freq_filter=freq,
            freq_cutoff_ratio=0.5,
        )
        model = DLinear_A.Model(cfg).to(device)
        out = model(x)
        assert out.shape == (batch_size, pred_len, channels), f"Unexpected shape: {out.shape}"
        assert torch.isfinite(out).all(), "Non-finite output detected!"

        loss = criterion(out, y_true)
        loss.backward()
        for name, param in model.named_parameters():
            assert param.grad is not None, f"Missing gradient on {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"

        print(f"[PASS] {label} | params: {count_params(model):>9,} | out: {tuple(out.shape)} | loss: {loss.item():.4f}")

    # Verify Exp_Main registry integration
    exp_args = SimpleNamespace(
        model="DLinear_A",
        seq_len=seq_len,
        pred_len=pred_len,
        enc_in=channels,
        individual=False,
        moving_avg=25,
        use_revin=1,
        use_multiscale=1,
        ms_kernels="13,25,49",
        use_freq_filter=1,
        freq_cutoff_ratio=0.5,
        use_gpu=torch.cuda.is_available(),
        gpu=0,
        use_multi_gpu=False,
    )
    exp = Exp_Main(exp_args)
    out = exp.model(x)
    assert out.shape == (batch_size, pred_len, channels)
    print("[PASS] Exp_Main(model='DLinear_A') registry & GPU forward check OK!")


if __name__ == "__main__":
    run_ablation_check()
