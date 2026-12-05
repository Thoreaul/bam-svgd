"""Stein variational gradient descent (Liu & Wang, 2016) and preconditioned variants.

All samplers here are deterministic given their inputs: randomness enters only
through the initial particles and (for stochastic targets) the score function,
both of which are supplied by the caller.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .kernels import (
    median_heuristic_euclidean,
    median_heuristic_mahalanobis,
    svgd_direction_mahalanobis,
    svgd_direction_rbf,
)

ScoreFn = Callable[[np.ndarray], np.ndarray]
Callback = Callable[[int, np.ndarray], None]


class _AdaGradLW:
    """Per-coordinate step-size adaptation used in the reference SVGD code of Liu & Wang (2016).

    ``G_1 = u_1^2`` and ``G_t = alpha G_{t-1} + (1 - alpha) u_t^2``; the update
    is ``u_t / (fudge + sqrt(G_t))``. (Despite its name in that code this is an
    RMSProp-style moving average, not cumulative AdaGrad.)
    """

    def __init__(self, alpha: float = 0.9, fudge: float = 1e-6):
        self.alpha, self.fudge, self.G = alpha, fudge, None

    def __call__(self, u: np.ndarray) -> np.ndarray:
        self.G = u**2 if self.G is None else self.alpha * self.G + (1 - self.alpha) * u**2
        return u / (self.fudge + np.sqrt(self.G))


def run_svgd(
    score_fn: ScoreFn,
    X0: np.ndarray,
    n_iter: int,
    step_size: float,
    *,
    bandwidth_mult: float = 1.0,
    callback: Callback | None = None,
) -> np.ndarray:
    """Vanilla SVGD with the Euclidean RBF kernel and median-heuristic bandwidth.

    Update::

        x_i <- x_i + step_size * phi(x_i)

    This is the implementation used by the original-protocol experiments. The
    revised experiments run vanilla SVGD through :func:`run_preconditioned_svgd`
    with ``P = A_inv = I``, so that every SVGD variant shares one code path.

    Args:
        score_fn: Maps particles ``(n, d)`` to ``grad log p``, shape ``(n, d)``.
        X0: Initial particles, shape ``(n, d)``. Not modified.
        n_iter: Number of SVGD iterations.
        step_size: Constant step size.
        bandwidth_mult: Multiplier applied to the median-heuristic bandwidth.
        callback: Optional ``callback(t, X)`` invoked after iteration
            ``t = 1, ..., n_iter``.

    Returns:
        Final particles, shape ``(n, d)``.
    """
    X = X0.copy()
    for t in range(1, n_iter + 1):
        scores = score_fn(X)
        h = median_heuristic_euclidean(X) * bandwidth_mult
        phi = svgd_direction_rbf(X, scores, h)
        X = X + step_size * phi
        if callback is not None:
            callback(t, X)
    return X


def run_preconditioned_svgd(
    score_fn: ScoreFn,
    X0: np.ndarray,
    n_iter: int,
    step_size: float,
    preconditioner: np.ndarray,
    A_inv: np.ndarray,
    *,
    bandwidth_mult: float = 1.0,
    width_factor: float = 1.0,
    adagrad: bool = False,
    callback: Callback | None = None,
) -> np.ndarray:
    """SVGD with a constant preconditioner and matching Mahalanobis kernel.

    Update::

        x_i <- x_i + step_size * P phi_A(x_i)

    where ``phi_A`` uses the kernel ``exp(-(x-y)^T A_inv (x-y) / (w h))``. In
    BaM-SVGD, ``P = Sigma*`` and ``A_inv`` is (a regularised) ``Sigma*^{-1}``;
    with ``P = A_inv = I`` this is vanilla SVGD.

    Args:
        score_fn: Maps particles ``(n, d)`` to ``grad log p``, shape ``(n, d)``.
        X0: Initial particles, shape ``(n, d)``. Not modified.
        n_iter: Number of SVGD iterations.
        step_size: Step size.
        preconditioner: Symmetric matrix ``P``, shape ``(d, d)``.
        A_inv: Symmetric matrix defining the kernel metric, shape ``(d, d)``.
        bandwidth_mult: Multiplier applied to the median-heuristic bandwidth.
        width_factor: ``w`` in the kernel exponent (see :mod:`bamsvgd.kernels`).
        adagrad: Rescale the update per coordinate as in Liu & Wang's reference
            code (see :class:`_AdaGradLW`).
        callback: Optional ``callback(t, X)`` invoked after each iteration.

    Returns:
        Final particles, shape ``(n, d)``.
    """
    X = X0.copy()
    ada = _AdaGradLW() if adagrad else None
    for t in range(1, n_iter + 1):
        scores = score_fn(X)
        h = median_heuristic_mahalanobis(X, A_inv) * bandwidth_mult
        phi = svgd_direction_mahalanobis(X, scores, h, A_inv, width_factor)
        # P is symmetric, so (P phi_i)^T for all rows is phi @ P.
        u = phi @ preconditioner
        X = X + step_size * (ada(u) if ada is not None else u)
        if callback is not None:
            callback(t, X)
    return X


def run_hessian_precond_svgd(
    score_fn: ScoreFn,
    neg_hessian_fn: Callable[[np.ndarray], np.ndarray],
    X0: np.ndarray,
    n_iter: int,
    step_size: float,
    *,
    bandwidth_mult: float = 1.0,
    width_factor: float = 1.0,
    jitter: float = 1e-8,
    callback: Callback | None = None,
) -> np.ndarray:
    """Matrix-valued-kernel SVGD with the averaged-Hessian preconditioner (Wang et al., 2019).

    At every iteration ``Q = mean_i(-grad^2 log p(x_i))`` is recomputed from the
    current particles; the kernel metric is ``Q`` and the preconditioner is
    ``Q^{-1}``, i.e. the "Matrix-SVGD (average)" variant of Wang et al. (2019).
    This is the closest existing alternative to BaM-SVGD: it uses curvature
    (second derivatives) where BaM-SVGD uses a gradient-only Gaussian fit.

    Args:
        score_fn: Maps particles ``(n, d)`` to ``grad log p``, shape ``(n, d)``.
        neg_hessian_fn: Maps particles ``(n, d)`` to the particle-averaged
            negative Hessian of ``log p``, shape ``(d, d)``.
        X0: Initial particles, shape ``(n, d)``. Not modified.
        n_iter: Number of iterations.
        step_size: Step size.
        bandwidth_mult: Multiplier applied to the median-heuristic bandwidth.
        width_factor: ``w`` in the kernel exponent.
        jitter: Ridge added to ``Q`` before inversion.
        callback: Optional ``callback(t, X)`` invoked after each iteration.

    Returns:
        Final particles, shape ``(n, d)``.
    """
    d = X0.shape[1]
    X = X0.copy()
    for t in range(1, n_iter + 1):
        Q = neg_hessian_fn(X)
        Q = 0.5 * (Q + Q.T) + jitter * np.eye(d)
        P = np.linalg.inv(Q)
        scores = score_fn(X)
        h = median_heuristic_mahalanobis(X, Q) * bandwidth_mult
        phi = svgd_direction_mahalanobis(X, scores, h, Q, width_factor)
        X = X + step_size * (phi @ P)
        if callback is not None:
            callback(t, X)
    return X


def run_empirical_precond_svgd(
    score_fn: ScoreFn,
    X0: np.ndarray,
    n_iter: int,
    step_size: float,
    *,
    refresh_every: int = 5,
    reg: float = 1e-4,
    bandwidth_mult: float = 1.0,
    width_factor: float = 1.0,
    callback: Callback | None = None,
) -> np.ndarray:
    """Baseline: SVGD preconditioned by the particles' own empirical covariance.

    The preconditioner ``P = Cov(X) + reg * I`` is computed from the initial
    particles and refreshed before every iteration whose zero-based index is a
    positive multiple of ``refresh_every``. The kernel metric is ``P^{-1}``.

    Args:
        score_fn: Maps particles ``(n, d)`` to ``grad log p``, shape ``(n, d)``.
        X0: Initial particles, shape ``(n, d)``. Not modified.
        n_iter: Number of SVGD iterations.
        step_size: Constant step size.
        refresh_every: Refresh period of the empirical covariance.
        reg: Ridge added to the empirical covariance.
        bandwidth_mult: Multiplier applied to the median-heuristic bandwidth.
        width_factor: ``w`` in the kernel exponent.
        callback: Optional ``callback(t, X)`` invoked after each iteration.

    Returns:
        Final particles, shape ``(n, d)``.

    Raises:
        numpy.linalg.LinAlgError: If the empirical covariance becomes singular
            (this happens when the particles diverge).
    """
    d = X0.shape[1]
    X = X0.copy()
    P = _biased_cov(X) + reg * np.eye(d)
    A_inv = np.linalg.inv(P)
    for i in range(n_iter):
        if i > 0 and i % refresh_every == 0:
            P = _biased_cov(X) + reg * np.eye(d)
            A_inv = np.linalg.inv(P)
        scores = score_fn(X)
        h = median_heuristic_mahalanobis(X, A_inv) * bandwidth_mult
        phi = svgd_direction_mahalanobis(X, scores, h, A_inv, width_factor)
        X = X + step_size * (phi @ P)
        if callback is not None:
            callback(i + 1, X)
    return X


def _biased_cov(X: np.ndarray) -> np.ndarray:
    Xc = X - X.mean(axis=0)
    return (Xc.T @ Xc) / X.shape[0]
