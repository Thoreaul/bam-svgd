"""Evaluation metrics for particle approximations."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.linalg import sqrtm
from scipy.special import expit


# --------------------------------------------------------------------------
# Moments and Gaussian metrics (Experiment 1)
# --------------------------------------------------------------------------
def empirical_moments(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sample mean and 1/n-normalised covariance of particles ``X`` (n, d)."""
    mu = X.mean(axis=0)
    Xc = X - mu
    return mu, (Xc.T @ Xc) / X.shape[0]


def cov_rel_error(Sigma_hat: np.ndarray, Sigma_true: np.ndarray) -> float:
    """Relative Frobenius error ``||Sigma_hat - Sigma||_F / ||Sigma||_F``."""
    return float(np.linalg.norm(Sigma_hat - Sigma_true, "fro") / np.linalg.norm(Sigma_true, "fro"))


def cov_error_whitened(Sigma_hat: np.ndarray, Sigma_true: np.ndarray) -> float:
    """Affine-invariant covariance error ``||Sigma^{-1/2} Sigma_hat Sigma^{-1/2} - I||_F``.

    Unlike :func:`cov_rel_error`, this is unchanged by any invertible linear
    reparameterisation of the target, so errors along a direction of variance
    1/kappa count as much as errors along a direction of variance 1. For iid
    samples of size n from N(mu, Sigma) its expectation is about sqrt(d (d + 1) / n).
    """
    evals, evecs = np.linalg.eigh(Sigma_true)
    W = evecs @ np.diag(evals**-0.5) @ evecs.T
    return float(np.linalg.norm(W @ Sigma_hat @ W - np.eye(Sigma_true.shape[0]), "fro"))


def w2_gaussian_sq(mu1, S1, mu2, S2) -> float:
    """Squared 2-Wasserstein distance between ``N(mu1, S1)`` and ``N(mu2, S2)``.

    ``||mu1 - mu2||^2 + tr(S1 + S2 - 2 (S1^{1/2} S2 S1^{1/2})^{1/2})``.
    """
    S1_half = np.real(sqrtm(S1))
    cross = np.real(sqrtm(S1_half @ S2 @ S1_half))
    return float(np.sum((mu1 - mu2) ** 2) + np.trace(S1 + S2 - 2.0 * cross))


def minor_axis_sd(Sigma_hat: np.ndarray, Sigma_true: np.ndarray) -> tuple[float, float]:
    """Standard deviation along the minor principal axis of ``Sigma_true``.

    Returns ``(sd under Sigma_hat, sd under Sigma_true)``.
    """
    eigvals, eigvecs = np.linalg.eigh(Sigma_true)
    v = eigvecs[:, 0]
    return float(np.sqrt(max(v @ Sigma_hat @ v, 0.0))), float(np.sqrt(eigvals[0]))


def gaussian_fit_metrics(
    X: np.ndarray, Sigma_true: np.ndarray, mu_true: np.ndarray | None = None
) -> dict:
    """Moment-based metrics of particles against a Gaussian target.

    Returns NaN for every metric if ``X`` contains non-finite values.
    """
    keys = ("cov_rel_err", "mean_err", "w2_sq", "minor_sd", "minor_sd_true", "minor_sd_ratio")
    if not np.all(np.isfinite(X)):
        return {k: float("nan") for k in keys}
    if mu_true is None:
        mu_true = np.zeros(Sigma_true.shape[0])
    mu_hat, S_hat = empirical_moments(X)
    sd_hat, sd_true = minor_axis_sd(S_hat, Sigma_true)
    return {
        "cov_rel_err": cov_rel_error(S_hat, Sigma_true),
        "mean_err": float(np.linalg.norm(mu_hat - mu_true)),
        "w2_sq": w2_gaussian_sq(mu_hat, S_hat, mu_true, Sigma_true),
        "minor_sd": sd_hat,
        "minor_sd_true": sd_true,
        "minor_sd_ratio": sd_hat / sd_true,
    }


# --------------------------------------------------------------------------
# Multimodal metrics (Experiment 2)
# --------------------------------------------------------------------------
def mode_fractions(X: np.ndarray, means: np.ndarray) -> np.ndarray:
    """Fraction of particles whose nearest mode centre (Euclidean) is mode k."""
    labels = np.argmin(np.linalg.norm(X[:, None, :] - means[None, :, :], axis=-1), axis=1)
    return np.array([(labels == k).mean() for k in range(means.shape[0])])


def mode_coverage(X: np.ndarray, means: np.ndarray, radius: float = 1.0, n_min: int = 5) -> int:
    """Number of modes with at least ``n_min`` particles within ``radius`` of the centre."""
    return int(sum((np.linalg.norm(X - m, axis=1) < radius).sum() >= n_min for m in means))


def mode_entropy(X: np.ndarray, means: np.ndarray) -> float:
    """Entropy of :func:`mode_fractions` (maximum ``log K`` for an even split)."""
    f = mode_fractions(X, means)
    return float(-np.sum(f * np.log(f + 1e-12)))


def sliced_w2(
    X: np.ndarray, Y: np.ndarray, n_projections: int = 50, rng: np.random.Generator | None = None
) -> float:
    """Sliced 2-Wasserstein distance between two empirical distributions.

    Averages the squared 1D W2 distance over random unit directions and takes
    the square root. If the sample sizes differ, the larger sorted projection
    is subsampled at evenly spaced quantile indices. The default generator is
    ``default_rng(0)``, so repeated calls use the same directions.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    dirs = rng.standard_normal((n_projections, X.shape[1]))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    total = 0.0
    for v in dirs:
        xp, yp = np.sort(X @ v), np.sort(Y @ v)
        m = min(len(xp), len(yp))
        if len(xp) != m:
            xp = xp[np.linspace(0, len(xp) - 1, m).astype(int)]
        if len(yp) != m:
            yp = yp[np.linspace(0, len(yp) - 1, m).astype(int)]
        total += np.mean((xp - yp) ** 2)
    return float(np.sqrt(total / n_projections))


def mixture_metrics(
    X: np.ndarray, means: np.ndarray, log_prob: Callable, reference: np.ndarray
) -> dict:
    """All Experiment-2 metrics for particles ``X``."""
    return {
        "mode_coverage": mode_coverage(X, means),
        "mode_fractions": mode_fractions(X, means),
        "mode_entropy": mode_entropy(X, means),
        "sliced_w2": sliced_w2(X, reference),
        "avg_log_lik": float(np.mean(log_prob(X))),
    }


# --------------------------------------------------------------------------
# Predictive metrics (Experiment 3)
# --------------------------------------------------------------------------
def predictive_proba(X: np.ndarray, beta_samples: np.ndarray) -> np.ndarray:
    """Posterior-predictive ``P(y = +1 | x)`` averaged over ``beta_samples`` (m, d)."""
    return expit(X @ beta_samples.T).mean(axis=1)


def predictive_accuracy(X: np.ndarray, y: np.ndarray, beta_samples: np.ndarray) -> float:
    """Accuracy of the posterior-predictive classifier (threshold 0.5, labels ±1)."""
    yhat = np.where(predictive_proba(X, beta_samples) >= 0.5, 1, -1)
    return float((yhat == y).mean())


def predictive_log_likelihood(X: np.ndarray, y: np.ndarray, beta_samples: np.ndarray) -> float:
    """Mean posterior-predictive log-likelihood (probabilities floored at 1e-9)."""
    p = predictive_proba(X, beta_samples)
    eps = 1e-9
    return float(np.mean(np.where(y == 1, np.log(p + eps), np.log(1 - p + eps))))
