"""Hamiltonian Monte Carlo used to compute reference posterior moments, with convergence diagnostics.

This is not one of the compared methods; it provides a long-run "ground truth"
against which the approximate methods are scored. Chains are run in parallel
(vectorised over chains) with a fixed, user-supplied inverse mass matrix
(typically the Laplace covariance) and a step size adapted during warm-up.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

LogProbGrad = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


@dataclass
class HMCResult:
    """Output of :func:`run_hmc`.

    Attributes:
        samples: Post-warm-up draws, shape ``(chains, n_samples, d)``.
        accept_rate: Mean Metropolis acceptance probability after warm-up.
        step_size: Step size used after warm-up.
        n_grads: Total gradient evaluations (per chain).
    """

    samples: np.ndarray
    accept_rate: float
    step_size: float
    n_grads: int


def run_hmc(
    log_prob_and_grad: LogProbGrad,
    x0: np.ndarray,
    n_warmup: int,
    n_samples: int,
    inv_mass: np.ndarray,
    rng: np.random.Generator,
    *,
    n_leapfrog: int = 10,
    step_size: float = 0.1,
    target_accept: float = 0.8,
) -> HMCResult:
    """Multi-chain HMC with a dense mass matrix.

    Kinetic energy ``p^T M^{-1} p / 2`` with ``M^{-1} = inv_mass``. During
    warm-up the log step size follows a Robbins-Monro update towards the target
    acceptance probability; afterwards it is fixed to the average over the
    second half of warm-up. Each trajectory length is jittered uniformly in
    ``[0.8, 1.2]`` times the step size to avoid periodic behaviour.

    Args:
        log_prob_and_grad: Maps ``(chains, d)`` to ``(log p, grad log p)``.
        x0: Initial states, shape ``(chains, d)``.
        n_warmup: Warm-up iterations (discarded).
        n_samples: Retained iterations.
        inv_mass: Inverse mass matrix, shape ``(d, d)``, symmetric positive definite.
        rng: Random generator.
        n_leapfrog: Leapfrog steps per iteration.
        step_size: Initial step size.
        target_accept: Target mean acceptance probability during warm-up.
    """
    C, d = x0.shape
    L_mass = np.linalg.cholesky(np.linalg.inv(inv_mass))  # p ~ N(0, M)
    x = x0.copy()
    lp, g = log_prob_and_grad(x)
    log_eps, warm_log_eps = np.log(step_size), []
    out = np.empty((C, n_samples, d))
    acc_after = []
    for it in range(n_warmup + n_samples):
        eps = np.exp(log_eps) * rng.uniform(0.8, 1.2)
        p = rng.standard_normal((C, d)) @ L_mass.T
        h0 = -lp + 0.5 * np.einsum("cd,de,ce->c", p, inv_mass, p)
        xn, gn = x.copy(), g.copy()
        pn = p + 0.5 * eps * gn
        for k in range(n_leapfrog):
            xn = xn + eps * pn @ inv_mass
            lpn, gn = log_prob_and_grad(xn)
            if k < n_leapfrog - 1:
                pn = pn + eps * gn
        pn = pn + 0.5 * eps * gn
        h1 = -lpn + 0.5 * np.einsum("cd,de,ce->c", pn, inv_mass, pn)
        with np.errstate(over="ignore", invalid="ignore"):
            a = np.minimum(1.0, np.exp(h0 - h1))
        a = np.where(np.isfinite(a), a, 0.0)
        accept = rng.random(C) < a
        x[accept], lp[accept], g[accept] = xn[accept], lpn[accept], gn[accept]
        if it < n_warmup:
            log_eps += (a.mean() - target_accept) / (it + 10) ** 0.6
            if it >= n_warmup // 2:
                warm_log_eps.append(log_eps)
            if it == n_warmup - 1:
                log_eps = float(np.mean(warm_log_eps)) if warm_log_eps else log_eps
        else:
            out[:, it - n_warmup] = x
            acc_after.append(a.mean())
    return HMCResult(
        samples=out,
        accept_rate=float(np.mean(acc_after)),
        step_size=float(np.exp(log_eps)),
        n_grads=(n_warmup + n_samples) * n_leapfrog,
    )


def split_rhat(samples: np.ndarray) -> np.ndarray:
    """Split-R-hat (Gelman et al., 2013) per coordinate for ``samples`` of shape (chains, n, d)."""
    C, n, d = samples.shape
    half = n // 2
    chains = np.concatenate([samples[:, :half], samples[:, half : 2 * half]], axis=0)
    k = half
    means = chains.mean(axis=1)
    W = chains.var(axis=1, ddof=1).mean(axis=0)
    B = k * means.var(axis=0, ddof=1)
    var_plus = (k - 1) / k * W + B / k
    return np.sqrt(var_plus / W)


def effective_sample_size(samples: np.ndarray) -> np.ndarray:
    """Multi-chain effective sample size per coordinate (Geyer's initial positive sequence)."""
    C, n, d = samples.shape
    x = samples - samples.mean(axis=1, keepdims=True)
    f = np.fft.rfft(x, n=2 * n, axis=1)
    acov = np.fft.irfft(f * np.conj(f), axis=1)[:, :n] / n  # (C, n, d)
    W = samples.var(axis=1, ddof=1).mean(axis=0)
    var_plus = (n - 1) / n * W + samples.mean(axis=1).var(axis=0, ddof=1)
    rho = 1.0 - (W - acov.mean(axis=0)) / var_plus  # (n, d)
    ess = np.empty(d)
    for j in range(d):
        tau, t = -1.0, 0
        while t + 1 < n:
            pair = rho[t, j] + rho[t + 1, j]
            if pair < 0:
                break
            tau += 2.0 * pair
            t += 2
        ess[j] = C * n / max(tau, 1e-12)
    return ess
