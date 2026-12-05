"""Kernels, bandwidth heuristics and the SVGD update direction.

Two kernels are used throughout the project.

Euclidean RBF kernel (vanilla SVGD)::

    k(x, y) = exp(-||x - y||^2 / h)

Mahalanobis RBF kernel (preconditioned SVGD), with A_inv the inverse of the
preconditioning matrix::

    k(x, y) = exp(-(x - y)^T A_inv (x - y) / (w h))

The width factor ``w`` defaults to 1, so that the Mahalanobis kernel with
``A_inv = I`` *is* the Euclidean kernel and, after whitening, BaM-SVGD is
exactly vanilla SVGD with the same bandwidth (see
``tests/test_kernels_svgd.py::test_whitening_equivalence``). The original
course-project experiments used ``w = 2``, i.e. a Mahalanobis kernel twice as
wide as the Euclidean one; ``experiments/original_protocol`` passes ``w = 2``
explicitly to reproduce them.

For both kernels the bandwidth is set by the median heuristic::

    h = median(pairwise squared distances) / log(n + 1)

where the distance is Euclidean or Mahalanobis respectively.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import pdist

_MIN_BANDWIDTH = 1e-8


def mahalanobis_sq_pairwise(X: np.ndarray, A_inv: np.ndarray) -> np.ndarray:
    """Pairwise squared Mahalanobis distances ``(x_i - x_j)^T A_inv (x_i - x_j)``.

    Uses the factorisation ``x_i^T A x_i + x_j^T A x_j - 2 x_i^T A x_j``, which
    costs two ``(n, d) x (d, d)`` matrix products instead of an
    ``O(n^2 d^2)`` einsum. ``A_inv`` must be symmetric. Small negative values
    caused by cancellation are clipped to zero.

    Args:
        X: Particles, shape ``(n, d)``.
        A_inv: Symmetric matrix, shape ``(d, d)``.

    Returns:
        Array of shape ``(n, n)``.
    """
    XA = X @ A_inv
    diag = np.sum(X * XA, axis=1)
    cross = X @ XA.T
    return np.maximum(diag[:, None] + diag[None, :] - 2.0 * cross, 0.0)


def median_heuristic_euclidean(X: np.ndarray) -> float:
    """Median-heuristic bandwidth for the Euclidean RBF kernel.

    Returns ``median(||x_i - x_j||)^2 / log(n + 1)`` over pairs ``i < j``,
    floored at ``1e-8``.
    """
    n = X.shape[0]
    med = np.median(pdist(X))
    return max(med**2 / np.log(n + 1.0), _MIN_BANDWIDTH)


def median_heuristic_mahalanobis(X: np.ndarray, A_inv: np.ndarray) -> float:
    """Median-heuristic bandwidth for the Mahalanobis RBF kernel.

    Returns ``median((x_i - x_j)^T A_inv (x_i - x_j)) / log(n + 1)`` over
    pairs ``i < j``, floored at ``1e-8``.
    """
    n = X.shape[0]
    sq = mahalanobis_sq_pairwise(X, A_inv)
    iu = np.triu_indices(n, k=1)
    return max(np.median(sq[iu]) / np.log(n + 1.0), _MIN_BANDWIDTH)


def svgd_direction_rbf(X: np.ndarray, scores: np.ndarray, h: float) -> np.ndarray:
    """SVGD update direction with the Euclidean RBF kernel ``exp(-r^2 / h)``.

    Computes, for every particle ``x_i``::

        phi(x_i) = (1/n) sum_j [ k(x_j, x_i) grad log p(x_j) + grad_{x_j} k(x_j, x_i) ]

    Since ``grad_{x_j} k(x_j, x_i) = -(2/h) (x_j - x_i) k(x_j, x_i)``, the
    repulsion term summed over ``j`` equals ``(2/h) (s_i x_i - (K X)_i)`` with
    ``s_i = sum_j K_ij``.

    Args:
        X: Particles, shape ``(n, d)``.
        scores: ``grad log p`` evaluated at the particles, shape ``(n, d)``.
        h: Bandwidth.

    Returns:
        Update direction, shape ``(n, d)``.
    """
    n = X.shape[0]
    diff = X[:, None, :] - X[None, :, :]
    sq = np.sum(diff**2, axis=-1)
    K = np.exp(-sq / h)
    K_sum = K.sum(axis=1, keepdims=True)
    repulsion = (2.0 / h) * (K_sum * X - K @ X)
    return (K @ scores + repulsion) / n


def svgd_direction_mahalanobis(
    X: np.ndarray,
    scores: np.ndarray,
    h: float,
    A_inv: np.ndarray,
    width_factor: float = 1.0,
) -> np.ndarray:
    """SVGD update direction with the Mahalanobis kernel ``exp(-r_A^2 / (w h))``.

    Here ``r_A^2 = (x - y)^T A_inv (x - y)`` and ``w = width_factor``. Since
    ``grad_{x_j} k(x_j, x_i) = -(2 / (w h)) A_inv (x_j - x_i) k(x_j, x_i)``, the
    repulsion term summed over ``j`` equals ``(2 / (w h)) A_inv (s_i x_i - (K X)_i)``.

    The caller applies the preconditioner afterwards
    (``x <- x + eps * P phi``); this function returns ``phi`` only.

    Args:
        X: Particles, shape ``(n, d)``.
        scores: ``grad log p`` evaluated at the particles, shape ``(n, d)``.
        h: Bandwidth.
        A_inv: Symmetric matrix defining the metric, shape ``(d, d)``.
        width_factor: ``w`` in the kernel exponent (1 = same convention as
            :func:`svgd_direction_rbf`).

    Returns:
        Update direction, shape ``(n, d)``.
    """
    n = X.shape[0]
    sq = mahalanobis_sq_pairwise(X, A_inv)
    K = np.exp(-sq / (width_factor * h))
    K_sum = K.sum(axis=1, keepdims=True)
    # Written as a division by (w h / 2) so that w = 2 reproduces the original
    # implementation bit for bit.
    repulsion = ((K_sum * X - K @ X) / (width_factor * h / 2.0)) @ A_inv
    return (K @ scores + repulsion) / n
