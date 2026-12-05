"""Tests for kernels, SVGD directions and the whitening equivalence behind BaM-SVGD."""

import numpy as np
import pytest
from scipy.linalg import sqrtm

from bamsvgd import run_hessian_precond_svgd, run_preconditioned_svgd, run_svgd
from bamsvgd.kernels import (
    mahalanobis_sq_pairwise,
    median_heuristic_euclidean,
    median_heuristic_mahalanobis,
    svgd_direction_mahalanobis,
    svgd_direction_rbf,
)


def random_spd(d, rng, cond=50.0):
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    return Q @ np.diag(np.geomspace(1.0, 1.0 / cond, d)) @ Q.T


@pytest.fixture
def setup():
    rng = np.random.default_rng(0)
    n, d = 30, 4
    X = rng.normal(size=(n, d))
    scores = rng.normal(size=(n, d))
    A = random_spd(d, rng)
    return X, scores, A, np.linalg.inv(A)


def naive_direction(X, scores, kernel, grad_kernel_first_arg):
    """phi(x_i) = (1/n) sum_j [k(x_j, x_i) s_j + grad_{x_j} k(x_j, x_i)], by explicit loops."""
    n = X.shape[0]
    phi = np.zeros_like(X)
    for i in range(n):
        for j in range(n):
            phi[i] += kernel(X[j], X[i]) * scores[j] + grad_kernel_first_arg(X[j], X[i])
    return phi / n


def test_mahalanobis_distance_matches_definition(setup):
    X, _, _, A_inv = setup
    diff = X[:, None, :] - X[None, :, :]
    expected = np.einsum("ijd,de,ije->ij", diff, A_inv, diff)
    np.testing.assert_allclose(mahalanobis_sq_pairwise(X, A_inv), expected, rtol=1e-10, atol=1e-12)


def test_mahalanobis_with_identity_is_euclidean(setup):
    X, *_ = setup
    sq = mahalanobis_sq_pairwise(X, np.eye(X.shape[1]))
    np.testing.assert_allclose(sq, np.sum((X[:, None] - X[None]) ** 2, axis=-1), atol=1e-12)
    np.testing.assert_allclose(np.diag(sq), 0.0, atol=1e-12)


def test_median_heuristics(setup):
    X, *_ = setup
    n = X.shape[0]
    iu = np.triu_indices(n, 1)
    dist = np.sqrt(np.sum((X[:, None] - X[None]) ** 2, axis=-1))[iu]
    assert median_heuristic_euclidean(X) == pytest.approx(np.median(dist) ** 2 / np.log(n + 1))
    assert median_heuristic_mahalanobis(X, np.eye(X.shape[1])) == pytest.approx(
        np.median(dist**2) / np.log(n + 1)
    )
    # Degenerate input: the bandwidth is floored rather than zero.
    assert median_heuristic_euclidean(np.zeros((5, 2))) == 1e-8


def test_rbf_direction_matches_naive(setup):
    X, scores, *_ = setup
    h = 1.7
    k = lambda x, y: np.exp(-np.sum((x - y) ** 2) / h)
    grad_k = lambda x, y: -(2.0 / h) * (x - y) * k(x, y)
    np.testing.assert_allclose(
        svgd_direction_rbf(X, scores, h),
        naive_direction(X, scores, k, grad_k),
        rtol=1e-10,
        atol=1e-12,
    )


@pytest.mark.parametrize("w", [1.0, 2.0])
def test_mahalanobis_direction_matches_naive(setup, w):
    X, scores, _, A_inv = setup
    h = 0.9
    k = lambda x, y: np.exp(-(x - y) @ A_inv @ (x - y) / (w * h))
    grad_k = lambda x, y: -(2.0 / (w * h)) * (A_inv @ (x - y)) * k(x, y)
    np.testing.assert_allclose(
        svgd_direction_mahalanobis(X, scores, h, A_inv, w),
        naive_direction(X, scores, k, grad_k),
        rtol=1e-10,
        atol=1e-12,
    )


def test_unit_width_mahalanobis_with_identity_is_rbf(setup):
    X, scores, *_ = setup
    np.testing.assert_allclose(
        svgd_direction_mahalanobis(X, scores, 1.3, np.eye(X.shape[1])),
        svgd_direction_rbf(X, scores, 1.3),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("w", [1.0, 2.0])
def test_whitening_equivalence(setup, w):
    """Preconditioned SVGD = vanilla SVGD in whitened coordinates.

    With y = A^{-1/2} x, kernel exp(-(x-y)^T A^{-1} (x-y) / (w h)) and update
    x <- x + eps A phi_A(x), the induced update on y is exactly vanilla SVGD on
    the whitened target with the RBF kernel exp(-||y - y'||^2 / (w h)) and
    scores A^{1/2} grad_x log p. With the default w = 1 the two methods use the
    same bandwidth; the original protocol (w = 2) corresponds to bandwidth 2h.
    """
    X, scores, A, A_inv = setup
    h = 0.8
    A_half = np.real(sqrtm(A))
    A_half_inv = np.linalg.inv(A_half)

    # Displacement in x-space under the preconditioned update (eps = 1).
    dx = svgd_direction_mahalanobis(X, scores, h, A_inv, w) @ A
    # Vanilla SVGD in y-space, mapped back to x-space.
    Y = X @ A_half_inv
    dy = svgd_direction_rbf(Y, scores @ A_half, w * h)
    np.testing.assert_allclose(dx, dy @ A_half, rtol=1e-9, atol=1e-11)


def test_hessian_svgd_on_gaussian_equals_exact_preconditioning():
    """For a Gaussian target the averaged Hessian is Sigma^{-1}, so Wang et al.'s
    matrix SVGD coincides with preconditioned SVGD using P = Sigma."""
    rng = np.random.default_rng(4)
    Sigma = random_spd(3, rng, 100.0)
    Si = np.linalg.inv(Sigma)
    X0 = rng.normal(size=(50, 3))
    a = run_hessian_precond_svgd(lambda x: -x @ Si, lambda x: Si, X0, 20, 0.1, jitter=0.0)
    b = run_preconditioned_svgd(lambda x: -x @ Si, X0, 20, 0.1, np.linalg.inv(Si), Si)
    np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-10)


def test_adagrad_update_matches_reference_rule():
    """One AdaGrad step from Liu & Wang's code: u / (1e-6 + |u|) on the first iteration."""
    rng = np.random.default_rng(5)
    X0 = rng.normal(size=(20, 2))
    d = X0.shape[1]
    X1 = run_preconditioned_svgd(lambda x: -x, X0, 1, 0.1, np.eye(d), np.eye(d), adagrad=True)
    u = svgd_direction_mahalanobis(X0, -X0, median_heuristic_mahalanobis(X0, np.eye(d)), np.eye(d))
    np.testing.assert_allclose(X1, X0 + 0.1 * u / (1e-6 + np.abs(u)), rtol=1e-12)


def test_svgd_recovers_standard_gaussian():
    """Sanity check: SVGD on N(0, I) from a shifted, contracted start.

    With the median-heuristic bandwidth SVGD slightly under-disperses
    (variance about 0.93 for n = 200 in 2D), hence the covariance tolerance.
    """
    rng = np.random.default_rng(1)
    X0 = 0.3 * rng.normal(size=(200, 2)) + 2.0
    X = run_svgd(lambda x: -x, X0, 2000, 0.1)
    np.testing.assert_allclose(X.mean(0), 0.0, atol=0.02)
    np.testing.assert_allclose(np.cov(X.T, bias=True), np.eye(2), atol=0.1)


def test_preconditioned_svgd_with_exact_preconditioner_is_affine_invariant():
    """With P = Sigma, convergence on N(0, Sigma) does not depend on its conditioning.

    The error is measured in whitened coordinates, ||Sigma^{-1/2} S Sigma^{-1/2} - I||_F,
    which is the natural (affine-invariant) scale. The two runs start from
    whitened particles that differ only by a rotation, and the whitened
    dynamics are rotation-equivariant, so the errors agree to round-off.
    """
    rng = np.random.default_rng(2)
    Z0 = rng.normal(size=(100, 2))
    errs = []
    for cond in (1.0, 1e4):
        Sigma = random_spd(2, np.random.default_rng(3), cond)
        L = np.linalg.cholesky(Sigma)
        Si = np.linalg.inv(Sigma)
        X = run_preconditioned_svgd(lambda x, Si=Si: -x @ Si, 0.5 * Z0 @ L.T, 100, 0.1, Sigma, Si)
        W = np.linalg.inv(np.real(sqrtm(Sigma)))
        errs.append(np.linalg.norm(W @ np.cov(X.T, bias=True) @ W - np.eye(2)))
    assert errs[1] == pytest.approx(errs[0], rel=1e-6)


def test_callback_and_no_mutation(setup):
    X, *_ = setup
    X0 = X.copy()
    seen = []
    run_svgd(lambda x: -x, X, 5, 0.1, callback=lambda t, Xt: seen.append(t))
    assert seen == [1, 2, 3, 4, 5]
    np.testing.assert_array_equal(X, X0)
