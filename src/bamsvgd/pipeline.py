"""BaM-SVGD: the full two-stage sampler.

Stage 1 (warm-up). Run BaM to obtain a Gaussian approximation N(mu*, Sigma*).

Stage 2 (particles). Draw n particles from N(mu*, Sigma*) and run SVGD with
the Mahalanobis kernel ``exp(-(x-y)^T Sigma*^{-1} (x-y) / h)`` and the
preconditioned update ``x <- x + eps * Sigma* phi(x)``.

After the change of variables ``y = Sigma*^{-1/2} x`` the second stage is
exactly vanilla SVGD on the whitened target (see the README and
``tests/test_svgd.py``), so its conditioning is governed by
``Sigma*^{-1/2} Sigma Sigma*^{-1/2}`` rather than by Sigma itself.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .bam import BaMResult, Schedule, run_bam
from .svgd import Callback, run_preconditioned_svgd

ScoreFn = Callable[[np.ndarray], np.ndarray]


@dataclass
class BaMSVGDResult:
    """Output of :func:`bam_svgd`.

    Attributes:
        X: Final particles, shape ``(n, d)``.
        X0: Particles at the start of the SVGD stage, shape ``(n, d)``.
        mu_star: BaM mean used for initialisation.
        Sigma_star: BaM covariance used as preconditioner.
        n_grads: Total score evaluations (BaM + SVGD).
        bam: Full BaM result (with history if requested).
    """

    X: np.ndarray
    X0: np.ndarray
    mu_star: np.ndarray
    Sigma_star: np.ndarray
    n_grads: int
    bam: BaMResult


def bam_svgd(
    score_fn: ScoreFn,
    *,
    dim: int,
    n_particles: int,
    bam_iters: int,
    bam_batch_size: int,
    bam_lambda: Schedule,
    svgd_iters: int,
    step_size: float,
    rng_bam: np.random.Generator,
    rng_init: np.random.Generator,
    svgd_score_fn: ScoreFn | None = None,
    bam_chol_jitter: float = 0.0,
    init_jitter: float = 0.0,
    metric_jitter: float = 0.0,
    bandwidth_mult: float = 1.0,
    kernel_width_factor: float = 1.0,
    bam_mu0: np.ndarray | None = None,
    record_bam_history: bool = False,
    callback: Callback | None = None,
) -> BaMSVGDResult:
    """Run BaM warm-up followed by BaM-preconditioned SVGD.

    BaM is initialised at ``N(0, I)``.

    Args:
        score_fn: Score used by the BaM stage (and by SVGD unless
            ``svgd_score_fn`` is given).
        dim: Dimension d.
        n_particles: Number of SVGD particles n.
        bam_iters: BaM iterations T_bam.
        bam_batch_size: BaM batch size B.
        bam_lambda: Constant BaM regularisation or schedule ``t -> lambda_t``.
        svgd_iters: SVGD iterations T_svgd.
        step_size: SVGD step size.
        rng_bam: Generator for the BaM batches.
        rng_init: Generator for the initial particles.
        svgd_score_fn: Optional separate score for the SVGD stage (e.g. an
            independent mini-batch stream).
        bam_chol_jitter: Ridge used inside BaM's sampling Cholesky.
        init_jitter: Ridge added to Sigma* before sampling the initial particles.
        metric_jitter: Ridge added to Sigma* before inverting it for the kernel.
        bandwidth_mult: Multiplier on the Mahalanobis median-heuristic bandwidth.
        kernel_width_factor: ``w`` in the kernel exponent (see :mod:`bamsvgd.kernels`).
        bam_mu0: Initial mean of the BaM warm-up (default: the origin); its
            initial covariance is the identity.
        record_bam_history: Store BaM iterates in ``result.bam``.
        callback: Optional ``callback(t, X)`` after each SVGD iteration.

    Returns:
        A :class:`BaMSVGDResult`.
    """
    warmup = run_bam(
        score_fn,
        np.zeros(dim) if bam_mu0 is None else np.asarray(bam_mu0, dtype=float),
        np.eye(dim),
        bam_iters,
        bam_batch_size,
        bam_lambda,
        rng_bam,
        chol_jitter=bam_chol_jitter,
        record_history=record_bam_history,
    )
    mu_star, Sigma_star = warmup.mu, warmup.Sigma

    L = np.linalg.cholesky(Sigma_star + init_jitter * np.eye(dim))
    X0 = mu_star + rng_init.standard_normal((n_particles, dim)) @ L.T
    A_inv = np.linalg.inv(Sigma_star + metric_jitter * np.eye(dim))

    X = run_preconditioned_svgd(
        svgd_score_fn if svgd_score_fn is not None else score_fn,
        X0,
        svgd_iters,
        step_size,
        preconditioner=Sigma_star,
        A_inv=A_inv,
        bandwidth_mult=bandwidth_mult,
        width_factor=kernel_width_factor,
        callback=callback,
    )
    return BaMSVGDResult(
        X=X,
        X0=X0,
        mu_star=mu_star,
        Sigma_star=Sigma_star,
        n_grads=warmup.n_grads + svgd_iters * n_particles,
        bam=warmup,
    )
