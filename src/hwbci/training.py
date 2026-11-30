"""Batching, augmentation, CTC training loop and evaluation."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .ctc import greedy_decode
from .model import CTCDecoder
from .text import encode, error_rates
from .types import Trial


def collate(
    xs: list[np.ndarray], texts: list[str] | None, days: list[int]
) -> dict[str, torch.Tensor]:
    """Pad a list of (T, C) arrays into a batch dict."""
    lengths = torch.tensor([len(x) for x in xs])
    x = torch.zeros(len(xs), int(lengths.max()), xs[0].shape[1])
    for i, a in enumerate(xs):
        x[i, : len(a)] = torch.from_numpy(a.astype(np.float32))
    batch = {"x": x, "lengths": lengths, "day": torch.tensor(days)}
    if texts is not None:
        tg = [torch.tensor(encode(t)) for t in texts]
        batch["targets"] = torch.cat(tg)
        batch["target_lengths"] = torch.tensor([len(t) for t in tg])
    return batch


def augment(
    x: torch.Tensor, white_sd: float, offset_sd: float, walk_sd: float, gen: torch.Generator
) -> torch.Tensor:
    """Augmentations of the types the original authors describe: white noise,
    a constant per-channel offset, and a per-channel random-walk drift."""
    b, t, c = x.shape
    dev = x.device
    if white_sd > 0:
        x = x + white_sd * torch.randn(x.shape, generator=gen, device=dev)
    if offset_sd > 0:
        x = x + offset_sd * torch.randn((b, 1, c), generator=gen, device=dev)
    if walk_sd > 0:
        steps = walk_sd * torch.randn((b, t, c), generator=gen, device=dev)
        x = x + steps.cumsum(1)
    return x


@dataclass
class TrainConfig:
    hidden: int = 256
    layers: int = 2
    stride: int = 2
    smooth_sd: float = 2.0
    dropout: float = 0.2
    bidirectional: bool = False
    bin_size: int = 2
    steps: int = 3000
    batch_size: int = 16
    lr: float = 2e-3
    weight_decay: float = 1e-2
    grad_clip: float = 5.0
    white_sd: float = 0.8
    offset_sd: float = 0.6
    walk_sd: float = 0.02
    aug_warmup: int = 0  # steps over which augmentation ramps linearly from 0 to full
    use_day_layer: bool = False
    seed: int = 0
    eval_every: int = 500


def build_model(cfg: TrainConfig, n_channels: int, n_days: int) -> CTCDecoder:
    return CTCDecoder(
        n_in=n_channels,
        hidden=cfg.hidden,
        layers=cfg.layers,
        stride=cfg.stride,
        smooth_sd=cfg.smooth_sd,
        dropout=cfg.dropout,
        bidirectional=cfg.bidirectional,
        n_days=n_days if cfg.use_day_layer else 0,
    )


@torch.no_grad()
def predict(
    model: CTCDecoder, trials: list[Trial], arrays: list[np.ndarray], device: str, bs: int = 16
) -> list[str]:
    """Greedy-decode every trial; ``arrays`` are the already-normalised/binned inputs."""
    model.eval()
    out: list[str] = []
    for i in range(0, len(trials), bs):
        sl = slice(i, i + bs)
        batch = collate(arrays[sl], None, [t.session for t in trials[sl]])
        lp, ol = model(batch["x"].to(device), batch["lengths"].to(device), batch["day"].to(device))
        lp = lp.cpu().numpy()
        out += [greedy_decode(lp[j, : int(ol[j])]) for j in range(len(lp))]
    return out


def evaluate(
    model: CTCDecoder, trials: list[Trial], arrays: list[np.ndarray], device: str
) -> dict[str, float]:
    hyps = predict(model, trials, arrays, device)
    return error_rates([t.text for t in trials], hyps)


def train(
    cfg: TrainConfig,
    train_trials: list[Trial],
    train_arrays: list[np.ndarray],
    val_trials: list[Trial] | None = None,
    val_arrays: list[np.ndarray] | None = None,
    n_days: int = 1,
    device: str = "cpu",
    log=print,
) -> tuple[CTCDecoder, list[dict]]:
    """Train with CTC on whole sentences. Returns (model, history)."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    n_ch = train_arrays[0].shape[1]
    model = build_model(cfg, n_ch, n_days).to(device)
    day = [p for n, p in model.named_parameters() if n.startswith("day_")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("day_")]
    # no weight decay on the per-day layers: they should stay near the identity, not shrink to zero
    groups = [{"params": rest}] + ([{"params": day, "weight_decay": 0.0}] if day else [])
    opt = torch.optim.AdamW(groups, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg.lr, total_steps=cfg.steps, pct_start=0.1
    )
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    hist: list[dict] = []
    t0 = time.time()
    for step in range(1, cfg.steps + 1):
        model.train()
        idx = rng.integers(0, len(train_arrays), cfg.batch_size)
        batch = collate(
            [train_arrays[i] for i in idx],
            [train_trials[i].text for i in idx],
            [train_trials[i].session for i in idx],
        )
        scale = min(1.0, step / cfg.aug_warmup) if cfg.aug_warmup else 1.0
        x = augment(
            batch["x"].to(device),
            scale * cfg.white_sd,
            scale * cfg.offset_sd,
            scale * cfg.walk_sd,
            gen,
        )
        lp, ol = model(x, batch["lengths"].to(device), batch["day"].to(device))
        loss = ctc(lp.transpose(0, 1), batch["targets"], ol.cpu(), batch["target_lengths"])
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        sched.step()
        if step % cfg.eval_every == 0 or step == cfg.steps:
            rec = {"step": step, "loss": loss.item(), "time_s": round(time.time() - t0, 1)}
            if val_trials is not None:
                rec.update(
                    {
                        f"val_{k}": v
                        for k, v in evaluate(model, val_trials, val_arrays, device).items()
                    }
                )
            hist.append(rec)
            log(rec)
    return model, hist
