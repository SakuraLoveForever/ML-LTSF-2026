import torch
import torch.nn as nn
import torch.nn.functional as F

from layers.revin import RevIN
from models.DLinear import moving_avg, series_decomp


class MultiScaleSeriesDecomp(nn.Module):
    """
    Multi-scale moving average decomposition with learnable softmax fusion weights.
    Replaces fixed single-window moving_avg(25) to capture multi-period trends (e.g. daily + weekly).
    """

    def __init__(self, kernel_sizes=(13, 25, 49)):
        super().__init__()
        self.kernel_sizes = tuple(int(k) for k in kernel_sizes)
        for k in self.kernel_sizes:
            if k < 3 or k % 2 == 0:
                raise ValueError(f"Each moving_avg kernel size must be an odd integer >= 3, got {k}.")
        self.moving_avgs = nn.ModuleList([moving_avg(k, stride=1) for k in self.kernel_sizes])
        self.scale_logits = nn.Parameter(torch.zeros(len(self.kernel_sizes)))

    def forward(self, x: torch.Tensor):
        # x: [Batch, Seq_Len, Channels]
        weights = F.softmax(self.scale_logits, dim=0)
        trend = sum(w * ma(x) for w, ma in zip(weights, self.moving_avgs))
        seasonal = x - trend
        return seasonal, trend


class FrequencyDenoiseFilter(nn.Module):
    """
    Lightweight rFFT low-pass & adaptive amplitude modulation filter for seasonal components.
    Inspired by FITS (ICLR 2024): suppresses high-frequency noise while preserving dominant periods,
    wrapped in a zero-initialized residual gate so training starts safely from baseline behavior.
    """

    def __init__(self, seq_len: int, cutoff_ratio: float = 0.5):
        super().__init__()
        self.seq_len = seq_len
        n_freqs = seq_len // 2 + 1
        self.cutoff_freq = max(2, min(n_freqs, int(n_freqs * cutoff_ratio)))
        # Learnable real-valued frequency response gain on retained low-frequency bins
        self.freq_weight = nn.Parameter(torch.ones(1, self.cutoff_freq, 1))
        # Residual blend gate: sigmoid(-2) ~ 0.12 for smooth optimization start
        self.gate = nn.Parameter(torch.tensor(-2.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [Batch, Seq_Len, Channels]
        x_fft = torch.fft.rfft(x, dim=1)
        filtered_fft = torch.zeros_like(x_fft)
        filtered_fft[:, : self.cutoff_freq, :] = x_fft[:, : self.cutoff_freq, :] * self.freq_weight
        x_denoised = torch.fft.irfft(filtered_fft, n=self.seq_len, dim=1)
        alpha = torch.sigmoid(self.gate)
        return (1.0 - alpha) * x + alpha * x_denoised


class Model(nn.Module):
    """
    Task-3 Enhanced DLinear (DLinear_A):
      1) RevIN reversible instance normalization (--use_revin 1/0)
      2) Multi-scale learnable decomposition (--use_multiscale 1/0, --ms_kernels 13,25,49)
      3) Lightweight rFFT seasonal frequency denoising (--use_freq_filter 1/0, --freq_cutoff_ratio 0.5)

    Interface strictly matches official LTSF-Linear models:
      Input:  x [Batch, Seq_Len, Channels]
      Output: y [Batch, Pred_Len, Channels]
    """

    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.individual = configs.individual
        self.channels = configs.enc_in

        # Ablation switches (default ON for DLinear_A)
        self.use_revin = bool(getattr(configs, "use_revin", 1))
        self.use_multiscale = bool(getattr(configs, "use_multiscale", 1))
        self.use_freq_filter = bool(getattr(configs, "use_freq_filter", 1))
        cutoff_ratio = float(getattr(configs, "freq_cutoff_ratio", 0.5))

        raw_kernels = getattr(configs, "ms_kernels", "13,25,49")
        if isinstance(raw_kernels, str):
            ms_kernels = tuple(int(k.strip()) for k in raw_kernels.split(",") if k.strip())
        else:
            ms_kernels = tuple(int(k) for k in raw_kernels)

        # 1. Normalization
        self.revin = RevIN(self.channels, affine=True) if self.use_revin else None

        # 2. Series decomposition
        if self.use_multiscale:
            self.decomposition = MultiScaleSeriesDecomp(ms_kernels)
        else:
            kernel_size = int(getattr(configs, "moving_avg", 25))
            self.decomposition = series_decomp(kernel_size)

        # 3. Optional frequency denoising on seasonal branch
        self.freq_filter = (
            FrequencyDenoiseFilter(self.seq_len, cutoff_ratio=cutoff_ratio)
            if self.use_freq_filter
            else None
        )

        # 4. Linear mapping layers (identical structure to official DLinear)
        if self.individual:
            self.Linear_Seasonal = nn.ModuleList(
                [nn.Linear(self.seq_len, self.pred_len) for _ in range(self.channels)]
            )
            self.Linear_Trend = nn.ModuleList(
                [nn.Linear(self.seq_len, self.pred_len) for _ in range(self.channels)]
            )
        else:
            self.Linear_Seasonal = nn.Linear(self.seq_len, self.pred_len)
            self.Linear_Trend = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [Batch, Seq_Len, Channels]
        if self.revin is not None:
            x = self.revin(x, mode="norm")

        seasonal_init, trend_init = self.decomposition(x)

        if self.freq_filter is not None:
            seasonal_init = self.freq_filter(seasonal_init)

        seasonal_init = seasonal_init.permute(0, 2, 1)  # [B, C, L]
        trend_init = trend_init.permute(0, 2, 1)        # [B, C, L]

        if self.individual:
            seasonal_output = torch.zeros(
                [seasonal_init.size(0), seasonal_init.size(1), self.pred_len],
                dtype=seasonal_init.dtype,
                device=seasonal_init.device,
            )
            trend_output = torch.zeros(
                [trend_init.size(0), trend_init.size(1), self.pred_len],
                dtype=trend_init.dtype,
                device=trend_init.device,
            )
            for i in range(self.channels):
                seasonal_output[:, i, :] = self.Linear_Seasonal[i](seasonal_init[:, i, :])
                trend_output[:, i, :] = self.Linear_Trend[i](trend_init[:, i, :])
        else:
            seasonal_output = self.Linear_Seasonal(seasonal_init)
            trend_output = self.Linear_Trend(trend_init)

        out = (seasonal_output + trend_output).permute(0, 2, 1)  # [B, T, C]

        # [Hook for Member 4]: Residual Gated Channel Mixing should be plugged in RIGHT HERE
        # (before RevIN denormalization so all channels share a comparable normalized scale).

        if self.revin is not None:
            out = self.revin(out, mode="denorm")

        return out
