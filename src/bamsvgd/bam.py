"""Batch-and-Match (BaM) variational inference with a full-covariance Gaussian family.

Implements Algorithm 1 of Cai et al. (2024), "Batch and match: black-box
variational inference with a score-based divergence" (ICML 2024).

At iteration t with current approximation N(mu, Sigma) and regularisation
lambda_t:

1. Batch step: draw z_1..z_B ~ N(mu, Sigma), evaluate g_b = grad log p(z_b),
   and form the batch means z_bar, g_bar and (1/B-normalised) covariances
   C (of z) and Gamma (of g).
2. Match step: with a = lambda_t / (1 + lambda_t)::

       U = lambda_t Gamma + a g_bar g_bar^T
       V = Sigma + lambda_t C + a (mu - z_bar)(mu - z_bar)^T
       Sigma' = 2 V (I + (I + 4 U V)^{1/2})^{-1}
       mu'    = mu / (1 + lambda_t) + a (Sigma' g_bar + z_bar)

The update only needs scores (no Hessians), which is what makes the resulting
covariance a cheap, black-box preconditioner for SVGD.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.linalg import sqrtm

ScoreFn = Callable[[np.ndarray], np.ndarray]
Schedule = float | Callable[[int], float]


@dataclass
class BaMResult:
    """Output of :func:`run_bam`.

    Attributes:
        mu: Final mean, shape ``(d,)``.
        Sigma: Final covariance, shape ``(d, d)``.
        n_grads: Number of score evaluations used (``n_iter * batch_size``).
        mu_hist: Means ``mu_0, ..., mu_T``, shape ``(T + 1, d)``, if recorded.
        Sigma_hist: Covariances, shape ``(T + 1, d, d)``, if recorded.
    """

    mu: np.ndarray
    Sigma: np.ndarray
    n_grads: int
    mu_hist: np.ndarray | None = None
    Sigma_hist: np.ndarray | None = None


def bam_step(
    mu: np.ndarray,
    Sigma: np.ndarray,
    score_fn: ScoreFn,
    batch_size: int,
    lam: float,
    rng: np.random.Generator,
    *,
    chol_jitter: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """One BaM iteration.

    Args:
        mu: Current mean, shape ``(d,)``.
        Sigma: Current covariance, shape ``(d, d)``.
        score_fn: Maps ``(B, d)`` points to ``grad log p``, shape ``(B, d)``.
        batch_size: Number of samples B per iteration.
        lam: Regularisation lambda_t > 0 (larger = bigger step).
        rng: Random generator used to draw the batch.
        chol_jitter: Ridge added to ``Sigma`` before the Cholesky factorisation
            used for sampling.

    Returns:
        Updated ``(mu, Sigma)``. ``Sigma`` is symmetrised.
    """
    d = mu.shape[0]
    L = np.linalg.cholesky(Sigma + chol_jitter * np.eye(d))
    z = mu + rng.standard_normal((batch_size, d)) @ L.T
    g = score_fn(z)

    z_bar = z.mean(axis=0)
    g_bar = g.mean(axis=0)
    zc = z - z_bar
    gc = g - g_bar
    C = (zc.T @ zc) / batch_size
    Gamma = (gc.T @ gc) / batch_size

    a = lam / (1.0 + lam)
    U = lam * Gamma + a * np.outer(g_bar, g_bar)
    V = Sigma + lam * C + a * np.outer(mu - z_bar, mu - z_bar)

    eye = np.eye(d)
    root = np.real(sqrtm(eye + 4.0 * U @ V))
    Sigma_new = 2.0 * V @ np.linalg.inv(eye + root)
    Sigma_new = 0.5 * (Sigma_new + Sigma_new.T)

    mu_new = (1.0 / (1.0 + lam)) * mu + a * (Sigma_new @ g_bar + z_bar)
    return mu_new, Sigma_new


def run_bam(
    score_fn: ScoreFn,
    mu0: np.ndarray,
    Sigma0: np.ndarray,
    n_iter: int,
    batch_size: int,
    lam: Schedule,
    rng: np.random.Generator,
    *,
    chol_jitter: float = 0.0,
    record_history: bool = False,
) -> BaMResult:
    """Run BaM for ``n_iter`` iterations.

    Args:
        score_fn: Maps ``(B, d)`` points to ``grad log p``, shape ``(B, d)``.
        mu0: Initial mean, shape ``(d,)``. Not modified.
        Sigma0: Initial covariance, shape ``(d, d)``. Not modified.
        n_iter: Number of iterations T.
        batch_size: Batch size B.
        lam: Constant lambda or a schedule ``t -> lambda_t`` (t is zero-based).
            Cai et al. recommend the constant ``lambda = B * d`` for Gaussian
            targets.
        rng: Random generator.
        chol_jitter: See :func:`bam_step`.
        record_history: If True, store all iterates in the result.

    Returns:
        A :class:`BaMResult`.
    """
    schedule = lam if callable(lam) else (lambda _t, _lam=float(lam): _lam)
    mu = mu0.copy()
    Sigma = Sigma0.copy()
    mu_hist = [mu.copy()] if record_history else None
    Sigma_hist = [Sigma.copy()] if record_history else None

    for t in range(n_iter):
        mu, Sigma = bam_step(
            mu, Sigma, score_fn, batch_size, schedule(t), rng, chol_jitter=chol_jitter
        )
        if record_history:
            mu_hist.append(mu.copy())
            Sigma_hist.append(Sigma.copy())

    return BaMResult(
        mu=mu,
        Sigma=Sigma,
        n_grads=n_iter * batch_size,
        mu_hist=np.array(mu_hist) if record_history else None,
        Sigma_hist=np.array(Sigma_hist) if record_history else None,
    )
