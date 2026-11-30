"""Splits, run configuration and logging shared by the scripts."""

from __future__ import annotations

import csv
import dataclasses
import json
import subprocess
from pathlib import Path

import numpy as np
import scipy.io
import torch
import yaml

from .data import DATA_ROOT, load_all
from .normalize import fit_global, prepare
from .training import TrainConfig, build_model, evaluate, predict, train
from .types import Trial


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def official_split(
    names: list[str], trials: list[Trial], which: str, val_frac: float = 0.08, seed: int = 0
) -> tuple[list[Trial], list[Trial], list[Trial]]:
    """Train/val/test using the dataset authors' partitions (``HeldOutBlocks``/``HeldOutTrials``).

    Their test indices are never used for fitting or model selection. A validation set is
    carved out of the *training* indices: the last training block of each session for
    HeldOutBlocks, a random ``val_frac`` of trials for HeldOutTrials.
    """
    part = scipy.io.loadmat(DATA_ROOT / "RNNTrainingSteps" / f"trainTestPartitions_{which}.mat")
    rng = np.random.default_rng(seed)
    train_t: list[Trial] = []
    val_t: list[Trial] = []
    test_t: list[Trial] = []
    for si, n in enumerate(names):
        tr_idx = set(np.ravel(part[n + "_train"]).tolist())
        te_idx = set(np.ravel(part[n + "_test"]).tolist())
        sess = [t for t in trials if t.session == si]
        tr = [t for t in sess if t.idx in tr_idx]
        test_t += [t for t in sess if t.idx in te_idx]
        if which == "HeldOutBlocks":
            blocks = sorted({t.block for t in tr})
            val_blocks = {blocks[-1]} if len(blocks) > 2 else set()
            val_t += [t for t in tr if t.block in val_blocks]
            train_t += [t for t in tr if t.block not in val_blocks]
        else:
            is_val = rng.random(len(tr)) < val_frac
            val_t += [t for t, v in zip(tr, is_val, strict=True) if v]
            train_t += [t for t, v in zip(tr, is_val, strict=True) if not v]
    assert not ({id(t) for t in test_t} & {id(t) for t in train_t + val_t})
    return train_t, val_t, test_t


@torch.no_grad()
def save_logprobs(model, trials, arrays, device, path: Path) -> None:
    """Store per-sentence log-probabilities (float16) so decoders can run without the data."""
    from .training import collate

    model.eval()
    out = {}
    for i, (t, a) in enumerate(zip(trials, arrays, strict=True)):
        b = collate([a], None, [t.session])
        lp, ol = model(b["x"].to(device), b["lengths"].to(device), b["day"].to(device))
        out[f"lp_{i}"] = lp[0, : int(ol[0])].cpu().numpy().astype(np.float16)
    out["refs"] = np.array([t.text for t in trials])
    out["sessions"] = np.array([t.session for t in trials])
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, **out)


def load_config(path: str | None, overrides: list[str]) -> dict:
    """YAML file + ``key=value`` overrides -> dict (values parsed as YAML)."""
    cfg = yaml.safe_load(Path(path).read_text()) if path else {}
    for o in overrides:
        k, v = o.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    return cfg


RUN_KEYS = {"name", "split", "norm_mode", "device", "final"}


def split_config(cfg: dict) -> tuple[TrainConfig, dict]:
    fields = {f.name for f in dataclasses.fields(TrainConfig)}
    tc = TrainConfig(**{k: v for k, v in cfg.items() if k in fields})
    extra = {k: v for k, v in cfg.items() if k in RUN_KEYS}
    unknown = set(cfg) - fields - RUN_KEYS
    if unknown:
        raise SystemExit(f"unknown config keys: {sorted(unknown)}")
    return tc, extra


def run_official(cfg: dict, out_root: Path = Path("results/runs"), ckpt_dir=Path("runs")) -> dict:
    """Train on an official partition, evaluate once on its test set, log everything."""
    tc, extra = split_config(cfg)
    name = extra.get("name", "run")
    which = extra.get("split", "HeldOutBlocks")
    mode = extra.get("norm_mode", "block")
    device = extra.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    names, trials = load_all()
    tr, va, te = official_split(names, trials, which, seed=tc.seed)
    stats = fit_global(tr)
    a_tr, a_va, a_te = (prepare(s, mode, stats, tc.bin_size) for s in (tr, va, te))
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    model, hist = train(
        tc,
        tr,
        a_tr,
        va,
        a_va,
        n_days=len(names),
        device=device,
        log=lambda r: print(name, r, flush=True),
    )
    with (out / "history.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for h in hist for k in h}))
        w.writeheader()
        w.writerows(hist)
    val_m = evaluate(model, va, a_va, device)
    # Test data is only touched by runs marked `final: true` (never for tuning runs).
    final = bool(extra.get("final", False))
    test_m = evaluate(model, te, a_te, device) if final else None
    hyps = predict(model, te, a_te, device) if final else []
    summary = {
        "name": name,
        "split": which,
        "norm_mode": mode,
        "seed": tc.seed,
        "git_commit": git_commit(),
        "n_train": len(tr),
        "n_val": len(va),
        "n_test": len(te),
        "n_params": sum(p.numel() for p in model.parameters()),
        "val": val_m,
        "test": test_m,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    if final:
        (out / "test_predictions.json").write_text(
            json.dumps(
                [
                    {"ref": t.text, "hyp": h, "session": names[t.session]}
                    for t, h in zip(te, hyps, strict=True)
                ],
                indent=1,
            )
        )
    save_logprobs(model, va, a_va, device, ckpt_dir / f"{name}_val_logprobs.npz")
    if final:
        save_logprobs(model, te, a_te, device, ckpt_dir / f"{name}_test_logprobs.npz")
    ckpt_dir.mkdir(exist_ok=True)
    torch.save({"model": model.state_dict(), "cfg": cfg, "stats": stats}, ckpt_dir / f"{name}.pt")
    return summary


__all__ = ["run_official", "official_split", "load_config", "build_model"]
