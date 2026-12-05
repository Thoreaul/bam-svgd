"""Covertype loading shared by the original and revised Experiment 3."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.datasets import load_svmlight_file

from experiments._common import REPO_ROOT

DEFAULT_DATA = REPO_ROOT / "data" / "covtype.libsvm.binary.scale.bz2"
N_SUBSAMPLE = 50_000
TRAIN_FRACTION = 0.8
DATA_SEED = 42


def load_data(path: Path):
    """Load, subsample, add an intercept and split. Labels are mapped to {-1, +1}."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python scripts/download_data.py` first.")
    X_all, y_all = load_svmlight_file(str(path))
    X_all = X_all.toarray().astype(np.float64)
    y_all = np.where(y_all == 1, 1, -1).astype(np.int64)

    rng = np.random.default_rng(DATA_SEED)
    idx = rng.choice(X_all.shape[0], N_SUBSAMPLE, replace=False)
    X, y = X_all[idx], y_all[idx]
    X = np.concatenate([np.ones((N_SUBSAMPLE, 1)), X], axis=1)
    perm = rng.permutation(N_SUBSAMPLE)
    n_train = int(TRAIN_FRACTION * N_SUBSAMPLE)
    return (X[perm[:n_train]], y[perm[:n_train]], X[perm[n_train:]], y[perm[n_train:]], X_all.shape)
