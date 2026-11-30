"""Loading the Willett et al. (2021) handwriting dataset (Dryad / Zenodo, CC0).

Expected layout after extraction (see ``scripts/download_data.py``)::

    data/handwritingBCIData/Datasets/<session>/sentences.mat
    data/handwritingBCIData/RNNTrainingSteps/trainTestPartitions_{HeldOutBlocks,HeldOutTrials}.mat

Neural features are 10 ms binned threshold-crossing counts for 192 electrodes.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import scipy.io

from .types import Trial

DATA_ROOT = Path("data/handwritingBCIData")


def session_date(name: str) -> dt.date:
    """``t5.2019.12.11`` -> date(2019, 12, 11)."""
    _, y, m, d = name.split(".")
    return dt.date(int(y), int(m), int(d))


def list_sentence_sessions(root: Path = DATA_ROOT) -> list[str]:
    """Session names (date order) that contain a sentences.mat file."""
    base = root / "Datasets"
    names = [p.name for p in base.iterdir() if (p / "sentences.mat").exists()]
    return sorted(names, key=session_date)


def _scalar_strings(arr) -> list[str]:
    """scipy returns MATLAB cell arrays of strings as object arrays; flatten them."""
    return [str(np.squeeze(a)) if not isinstance(a, str) else a for a in np.ravel(arr)]


def load_session(name: str, session_idx: int, root: Path = DATA_ROOT) -> list[Trial]:
    """All non-excluded sentence trials of one session as float32 arrays (T_i, 192)."""
    m = scipy.io.loadmat(root / "Datasets" / name / "sentences.mat")
    cube = m["neuralActivityCube"]
    n_bins = np.ravel(m["numTimeBinsPerSentence"]).astype(int)
    texts = _scalar_strings(m["intendedText"])
    blocks = np.ravel(m["sentenceBlockNums"]).astype(int)
    excluded = np.ravel(m["excludedSentences"]).astype(bool)
    conds = _scalar_strings(m["sentenceCondition"])
    trials = []
    for i in range(cube.shape[0]):
        if excluded[i]:
            continue
        x = np.ascontiguousarray(cube[i, : n_bins[i]])  # uint8 counts
        trials.append(Trial(x, texts[i], session_idx, int(blocks[i]), conds[i], idx=i))
    return trials


def load_all(root: Path = DATA_ROOT) -> tuple[list[str], list[Trial]]:
    """Sessions (date order) and every non-excluded trial, tagged with session index."""
    names = list_sentence_sessions(root)
    trials: list[Trial] = []
    for i, n in enumerate(names):
        trials += load_session(n, i, root)
    return names, trials
