"""Target distributions used in the experiments, exposed through their score functions.

All score functions accept a batch of points of shape ``(n, d)``; the GMM and
BLR scores also accept a single point of shape ``(d,)``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logsumexp

ScoreFn = Callable[[np.ndarray], np.ndarray]


# --------------------------------------------------------------------------
# Experiment 1: anisotropic Gaussian
# --------------------------------------------------------------------------
def anisotropic_gaussian_cov(kappa: float, theta: float = np.pi / 6) -> np.ndarray:
    """Covariance ``R(theta) diag(1, 1/kappa) R(theta)^T`` with condition number kappa."""
    D = np.diag([1.0, 1.0 / kappa])
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    return R @ D @ R.T


def gaussian_score(Sigma: np.ndarray) -> ScoreFn:
    """Score of the centred Gaussian ``N(0, Sigma)``: ``x -> -Sigma^{-1} x``."""
    Sigma_inv = np.linalg.inv(Sigma)

    def score(x: np.ndarray) -> np.ndarray:
        return -x @ Sigma_inv

    return score


# --------------------------------------------------------------------------
# Experiment 2: Gaussian mixture
# --------------------------------------------------------------------------
@dataclass
class GaussianMixture:
    """Mixture ``sum_k w_k N(mu_k, Sigma_k)``."""

    means: np.ndarray  # (K, d)
    covs: np.ndarray  # (K, d, d)
    weights: np.ndarray  # (K,)

    def __post_init__(self) -> None:
        K, d = self.means.shape
        self._cov_invs = np.linalg.inv(self.covs)
        log_dets = np.linalg.slogdet(self.covs)[1]
        self._log_const = np.log(self.weights) - 0.5 * log_dets - 0.5 * d * np.log(2 * np.pi)

    def _log_components(self, x: np.ndarray) -> np.ndarray:
        """``log(w_k N_k(x))`` for every component, shape ``(K, n)``."""
        diff = x[None, :, :] - self.means[:, None, :]
        quad = -0.5 * np.einsum("knd,kde,kne->kn", diff, self._cov_invs, diff)
        return self._log_const[:, None] + quad

    def score(self, x: np.ndarray) -> np.ndarray:
        """``grad log p(x) = sum_k r_k(x) (-Sigma_k^{-1} (x - mu_k))``.

        The responsibilities ``r_k`` are computed in log space (log-sum-exp)
        for numerical stability.
        """
        squeeze = x.ndim == 1
        if squeeze:
            x = x[None, :]
        lpk = self._log_components(x)
        r = np.exp(lpk - logsumexp(lpk, axis=0)[None, :])
        diff = x[None, :, :] - self.means[:, None, :]
        grad_k = -np.einsum("kij,knj->kni", self._cov_invs, diff)
        s = np.einsum("kn,knd->nd", r, grad_k)
        return s[0] if squeeze else s

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        """Normalised log-density."""
        squeeze = x.ndim == 1
        if squeeze:
            x = x[None, :]
        lp = logsumexp(self._log_components(x), axis=0)
        return lp[0] if squeeze else lp

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw ``n`` iid samples (component counts are multinomial)."""
        counts = rng.multinomial(n, self.weights)
        parts = []
        for k, count in enumerate(counts):
            if count == 0:
                continue
            L = np.linalg.cholesky(self.covs[k])
            parts.append(self.means[k] + rng.standard_normal((count, self.means.shape[1])) @ L.T)
        return np.concatenate(parts, axis=0)

    def moment_matched_gaussian(self) -> tuple[np.ndarray, np.ndarray]:
        """Mean and covariance of the mixture (the KL(p||q)-optimal Gaussian)."""
        mu = np.average(self.means, axis=0, weights=self.weights)
        second = sum(
            w * (S + np.outer(m, m)) for w, m, S in zip(self.weights, self.means, self.covs)
        )
        return mu, second - np.outer(mu, mu)


def collinear_gmm(separation: float = 2.0, mode_var: float = 1.0) -> GaussianMixture:
    """Equal-weight 2D mixture with modes at ``(-sep, 0), (0, 0), (sep, 0)``."""
    means = np.array([[-separation, 0.0], [0.0, 0.0], [separation, 0.0]])
    covs = np.array([mode_var * np.eye(2)] * 3)
    weights = np.array([1 / 3.0, 1 / 3.0, 1 / 3.0])
    return GaussianMixture(means, covs, weights)


# --------------------------------------------------------------------------
# Experiment 3: Bayesian logistic regression
# --------------------------------------------------------------------------
def blr_score(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float = 1.0,
    batch_size: int | None = None,
    rng: np.random.Generator | None = None,
) -> ScoreFn:
    """Score of the Bayesian logistic-regression posterior.

    ``p(beta | X, y) ∝ N(beta; 0, alpha^{-1} I) prod_i sigmoid(y_i beta^T x_i)``.

    Labels must be in ``{-1, +1}``. The likelihood gradient is
    ``sum_i (1 - sigmoid(y_i beta^T x_i)) y_i x_i``. If ``batch_size < N``, each
    call draws a mini-batch of ``batch_size`` rows uniformly *with replacement*
    and rescales the likelihood term by ``N / batch_size`` (unbiased estimator);
    the prior term is always exact.

    The returned function accepts ``beta`` of shape ``(d,)`` or ``(m, d)``; in
    the batched case all ``m`` parameter vectors share the same mini-batch.

    Args:
        X: Design matrix, shape ``(N, d)``.
        y: Labels in ``{-1, +1}``, shape ``(N,)``.
        alpha: Prior precision.
        batch_size: Mini-batch size, or None for the full-data gradient.
        rng: Generator for mini-batch indices (default: ``default_rng(0)``).
    """
    N = X.shape[0]
    if rng is None:
        rng = np.random.default_rng(0)

    def score(beta: np.ndarray) -> np.ndarray:
        squeeze = beta.ndim == 1
        if squeeze:
            beta = beta[None, :]
        if batch_size is not None and batch_size < N:
            idx = rng.integers(0, N, size=batch_size)
            Xb, yb = X[idx], y[idx]
            scale = N / batch_size
        else:
            Xb, yb = X, y
            scale = 1.0
        margins = beta @ Xb.T * yb[None, :]  # (m, batch)
        w = 1.0 - expit(margins)
        grad_lik = (w * yb[None, :]) @ Xb
        grad_lik *= scale
        g = -alpha * beta + grad_lik
        return g[0] if squeeze else g

    return score


def blr_neg_hessian(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float = 1.0,
    batch_size: int | None = None,
    rng: np.random.Generator | None = None,
) -> Callable[[np.ndarray], np.ndarray]:
    """Particle-averaged negative Hessian of the BLR log-posterior.

    For parameters ``beta_1..beta_m`` returns
    ``alpha I + sum_i c_i x_i x_i^T`` with
    ``c_i = mean_k s_ik (1 - s_ik)`` and ``s_ik = sigmoid(beta_k^T x_i)``
    (the label sign does not enter). With ``batch_size < N`` the sum runs over a
    mini-batch drawn with replacement and is rescaled by ``N / batch_size``.
    """
    N, d = X.shape
    if rng is None:
        rng = np.random.default_rng(0)

    def neg_hessian(beta: np.ndarray) -> np.ndarray:
        beta = np.atleast_2d(beta)
        if batch_size is not None and batch_size < N:
            Xb = X[rng.integers(0, N, size=batch_size)]
            scale = N / batch_size
        else:
            Xb, scale = X, 1.0
        s = expit(beta @ Xb.T)  # (m, batch)
        c = (s * (1.0 - s)).mean(axis=0)
        return alpha * np.eye(d) + scale * (Xb * c[:, None]).T @ Xb

    return neg_hessian


def blr_log_posterior(beta: np.ndarray, X: np.ndarray, y: np.ndarray, alpha: float = 1.0):
    """Unnormalised BLR log-posterior for ``beta`` of shape ``(d,)`` or ``(m, d)``."""
    squeeze = beta.ndim == 1
    if squeeze:
        beta = beta[None, :]
    margins = beta @ X.T * y[None, :]
    log_lik = -np.logaddexp(0, -margins).sum(axis=1)
    log_prior = -0.5 * alpha * np.sum(beta**2, axis=1)
    lp = log_prior + log_lik
    return lp[0] if squeeze else lp
