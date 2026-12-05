"""Mean-field Gaussian ADVI baseline (Kucukelbir et al., 2017) optimised with Adam."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

ScoreFn = Callable[[np.ndarray], np.ndarray]


@dataclass
class ADVIResult:
    """Output of :func:`run_advi`: q = N(mu, diag(sigma^2))."""

    mu: np.ndarray
    sigma: np.ndarray
    n_grads: int


def run_advi(
    score_fn: ScoreFn,
    dim: int,
    n_iter: int,
    lr: float,
    rng: np.random.Generator,
    *,
    beta1: float = 0.9,
    beta2: float = 0.999,
    adam_eps: float = 1e-8,
    log_sigma_bounds: tuple[float, float] = (-5.0, 5.0),
) -> ADVIResult:
    """Maximise the ELBO of a mean-field Gaussian by reparameterised gradient ascent.

    With ``z = mu + sigma * eps`` and ``eps ~ N(0, I)`` (one sample per step),
    the single-sample ELBO gradients are::

        d ELBO / d mu        = grad log p(z)
        d ELBO / d log sigma = grad log p(z) * sigma * eps + 1   (entropy term)

    Both parameter blocks are updated with Adam (bias-corrected). The
    unconstrained ``log sigma`` is clipped to ``log_sigma_bounds``. The
    initialisation is ``mu = 0``, ``sigma = 1``.

    Args:
        score_fn: Maps a point of shape ``(d,)`` to ``grad log p``, shape ``(d,)``.
        dim: Dimension d.
        n_iter: Number of Adam steps (one score evaluation each).
        lr: Adam learning rate.
        rng: Random generator for the reparameterisation noise.

    Returns:
        An :class:`ADVIResult`.
    """
    mu = np.zeros(dim)
    log_sigma = np.zeros(dim)
    m_mu, v_mu = np.zeros(dim), np.zeros(dim)
    m_ls, v_ls = np.zeros(dim), np.zeros(dim)

    for t in range(1, n_iter + 1):
        sigma = np.exp(log_sigma)
        eps = rng.standard_normal(dim)
        z = mu + sigma * eps
        gz = score_fn(z)
        g_mu = gz
        g_ls = gz * sigma * eps + 1.0

        m_mu = beta1 * m_mu + (1 - beta1) * g_mu
        v_mu = beta2 * v_mu + (1 - beta2) * g_mu**2
        m_hat = m_mu / (1 - beta1**t)
        v_hat = v_mu / (1 - beta2**t)
        mu = mu + lr * m_hat / (np.sqrt(v_hat) + adam_eps)

        m_ls = beta1 * m_ls + (1 - beta1) * g_ls
        v_ls = beta2 * v_ls + (1 - beta2) * g_ls**2
        m_hat = m_ls / (1 - beta1**t)
        v_hat = v_ls / (1 - beta2**t)
        log_sigma = log_sigma + lr * m_hat / (np.sqrt(v_hat) + adam_eps)
        log_sigma = np.clip(log_sigma, *log_sigma_bounds)

    return ADVIResult(mu=mu, sigma=np.exp(log_sigma), n_grads=n_iter)
