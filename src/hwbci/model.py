"""GRU encoder with CTC output, optional per-day input layer."""

from __future__ import annotations

import math

import torch
from torch import nn

from .text import N_CLASSES


def gaussian_kernel(sd_bins: float) -> torch.Tensor:
    """Normalised 1-D Gaussian kernel truncated at 3 SD (odd length)."""
    if sd_bins <= 0:
        return torch.ones(1)
    r = max(1, math.ceil(3 * sd_bins))
    x = torch.arange(-r, r + 1, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sd_bins) ** 2)
    return k / k.sum()


class CTCDecoder(nn.Module):
    """Neural features (B, T, C) -> per-step character log-probabilities.

    Pipeline: [per-day linear layer] -> Gaussian temporal smoothing ->
    concatenate ``stride`` consecutive bins (lower output rate) -> GRU stack ->
    linear -> log-softmax.
    """

    def __init__(
        self,
        n_in: int = 192,
        hidden: int = 256,
        layers: int = 2,
        stride: int = 2,
        smooth_sd: float = 2.0,
        dropout: float = 0.2,
        bidirectional: bool = False,
        n_days: int = 0,
        n_classes: int = N_CLASSES,
    ) -> None:
        super().__init__()
        self.stride = stride
        self.n_days = n_days
        if n_days:
            self.day_w = nn.Parameter(torch.eye(n_in).repeat(n_days, 1, 1))
            self.day_b = nn.Parameter(torch.zeros(n_days, n_in))
        self.register_buffer("kernel", gaussian_kernel(smooth_sd))
        self.in_drop = nn.Dropout(dropout)
        self.gru = nn.GRU(
            n_in * stride,
            hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        self.out = nn.Linear(hidden * (2 if bidirectional else 1), n_classes)

    def out_lengths(self, lengths: torch.Tensor) -> torch.Tensor:
        """Number of output steps for each input length."""
        return torch.div(lengths, self.stride, rounding_mode="floor").clamp(min=1)

    def forward(
        self, x: torch.Tensor, lengths: torch.Tensor, day: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (log_probs (B, T', C), output_lengths (B,))."""
        if self.n_days:
            assert day is not None, "model has a per-day layer; pass `day`"
            x = torch.einsum("btc,bcd->btd", x, self.day_w[day]) + self.day_b[day][:, None]
        k = self.kernel
        if len(k) > 1:
            b, t, c = x.shape
            xt = x.transpose(1, 2).reshape(b * c, 1, t)
            xt = nn.functional.conv1d(xt, k.view(1, 1, -1), padding=len(k) // 2)
            x = xt.reshape(b, c, t).transpose(1, 2)
        t_out = x.shape[1] // self.stride
        x = x[:, : t_out * self.stride].reshape(x.shape[0], t_out, -1)
        x = self.in_drop(x)
        out_len = self.out_lengths(lengths).clamp(max=t_out)
        packed = nn.utils.rnn.pack_padded_sequence(
            x, out_len.cpu(), batch_first=True, enforce_sorted=False
        )
        h, _ = self.gru(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=t_out)
        return self.out(h).log_softmax(-1), out_len
