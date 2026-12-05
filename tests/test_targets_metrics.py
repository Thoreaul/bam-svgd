"""Tests for target score functions and evaluation metrics."""

import numpy as np
import pytest

from bamsvgd.metrics import (
    cov_error_whitened,
    cov_rel_error,
    empirical_moments,
    gaussian_fit_metrics,
    mode_coverage,
    mode_entropy,
    mode_fractions,
    predictive_accuracy,
    sliced_w2,
    w2_gaussian_sq,
)
from bamsvgd.targets import (
    anisotropic_gaussian_cov,
    blr_log_posterior,
    blr_neg_hessian,
    blr_score,
    collinear_gmm,
    gaussian_score,
)


def finite_diff_grad(f, x, eps=1e-6):
    g = np.zeros_like(x)
    for i in range(x.size):
        e = np.zeros_like(x)
        e[i] = eps
        g[i] = (f(x + e) - f(x - e)) / (2 * eps)
    return g


@pytest.mark.parametrize("kappa", [1.0, 10.0, 1000.0])
def test_anisotropic_cov(kappa):
    S = anisotropic_gaussian_cov(kappa)
    np.testing.assert_allclose(S, S.T)
    np.testing.assert_allclose(np.linalg.eigvalsh(S), [1 / kappa, 1.0])


def test_gaussian_score():
    S = anisotropic_gaussian_cov(10.0)
    x = np.array([[0.3, -1.2], [2.0, 0.1]])
    np.testing.assert_allclose(gaussian_score(S)(x), -x @ np.linalg.inv(S))


def test_gmm_score_is_gradient_of_log_prob():
    gmm = collinear_gmm()
    rng = np.random.default_rng(0)
    for x in rng.normal(scale=2.0, size=(5, 2)):
        np.testing.assert_allclose(
            gmm.score(x), finite_diff_grad(gmm.log_prob, x), rtol=1e-6, atol=1e-8
        )
    X = rng.normal(size=(7, 2))
    np.testing.assert_allclose(gmm.score(X)[3], gmm.score(X[3]))


def test_gmm_density_normalised_and_moments():
    gmm = collinear_gmm()
    xs, ys = np.linspace(-10, 10, 801), np.linspace(-8, 8, 641)
    XX, YY = np.meshgrid(xs, ys)
    p = np.exp(gmm.log_prob(np.stack([XX.ravel(), YY.ravel()], 1)))
    assert p.sum() * (xs[1] - xs[0]) * (ys[1] - ys[0]) == pytest.approx(1.0, abs=1e-6)
    mu, S = gmm.moment_matched_gaussian()
    np.testing.assert_allclose(mu, 0.0, atol=1e-15)
    np.testing.assert_allclose(S, np.diag([1 + 8 / 3, 1.0]))
    samples = gmm.sample(200_000, np.random.default_rng(0))
    np.testing.assert_allclose(np.cov(samples.T), S, atol=0.03)


def _blr_data(seed=0, N=200, d=4):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(N, d))
    y = np.where(rng.random(N) < 0.5, 1, -1)
    return X, y


def test_blr_full_score_is_gradient_of_log_posterior():
    X, y = _blr_data()
    beta = np.random.default_rng(1).normal(size=4)
    np.testing.assert_allclose(
        blr_score(X, y, alpha=2.0)(beta),
        finite_diff_grad(lambda b: blr_log_posterior(b, X, y, alpha=2.0), beta),
        rtol=1e-6,
    )


def test_blr_neg_hessian_matches_finite_differences():
    X, y = _blr_data()
    beta = np.random.default_rng(3).normal(size=4)
    score = blr_score(X, y, alpha=2.0)
    H_fd = -np.stack([finite_diff_grad(lambda b, i=i: score(b)[i], beta) for i in range(4)])
    np.testing.assert_allclose(blr_neg_hessian(X, y, alpha=2.0)(beta), H_fd, rtol=1e-5, atol=1e-6)
    # Averaging over particles averages the curvature weights.
    B = np.random.default_rng(4).normal(size=(3, 4))
    avg = np.mean([blr_neg_hessian(X, y)(b) for b in B], axis=0)
    np.testing.assert_allclose(blr_neg_hessian(X, y)(B), avg, rtol=1e-12)


def test_blr_minibatch_score_is_unbiased():
    X, y = _blr_data()
    beta = np.random.default_rng(1).normal(size=4)
    full = blr_score(X, y)(beta)
    mb = blr_score(X, y, batch_size=20, rng=np.random.default_rng(0))
    est = np.mean([mb(beta) for _ in range(20_000)], axis=0)
    np.testing.assert_allclose(est, full, rtol=0.03, atol=0.3)


def test_blr_batched_input_shares_minibatch():
    X, y = _blr_data()
    B = np.random.default_rng(2).normal(size=(3, 4))
    out = blr_score(X, y, batch_size=10, rng=np.random.default_rng(0))(B)
    ref = blr_score(X, y, batch_size=10, rng=np.random.default_rng(0))
    assert out.shape == (3, 4)
    np.testing.assert_allclose(out[0], ref(B[0]))


def test_gaussian_metrics():
    S = anisotropic_gaussian_cov(10.0)
    assert w2_gaussian_sq(np.zeros(2), S, np.zeros(2), S) == pytest.approx(0.0, abs=1e-12)
    # Diagonal case: W2^2 = |m1 - m2|^2 + sum (sqrt(s1) - sqrt(s2))^2.
    w2 = w2_gaussian_sq(np.array([1.0, 0.0]), np.diag([4.0, 1.0]), np.zeros(2), np.diag([1.0, 9.0]))
    assert w2 == pytest.approx(1.0 + 1.0 + 4.0)
    assert cov_rel_error(2 * S, S) == pytest.approx(1.0)
    X = np.random.default_rng(0).normal(size=(10, 2))
    mu, C = empirical_moments(X)
    np.testing.assert_allclose(C, np.cov(X.T, bias=True))
    bad = gaussian_fit_metrics(np.full((5, 2), np.nan), S)
    assert all(np.isnan(v) for v in bad.values())


def test_mode_metrics():
    means = np.array([[-2.0, 0], [0, 0], [2.0, 0]])
    X = np.repeat(means, [10, 20, 10], axis=0)
    np.testing.assert_allclose(mode_fractions(X, means), [0.25, 0.5, 0.25])
    assert mode_coverage(X, means) == 3
    assert mode_coverage(X[:30], means) == 2
    even = np.repeat(means, 5, axis=0)
    assert mode_entropy(even, means) == pytest.approx(np.log(3))


def test_sliced_w2():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 2))
    assert sliced_w2(X, X) == pytest.approx(0.0)
    # A pure translation by c moves every 1D projection by <c, v>; E<c, v>^2 = |c|^2 / d.
    shift = np.array([3.0, 0.0])
    assert sliced_w2(X, X + shift, n_projections=4000) == pytest.approx(3.0 / np.sqrt(2), rel=0.05)


def test_predictive_accuracy():
    X = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]])
    y = np.array([1, -1, -1])
    beta = np.array([[5.0, -5.0]])
    assert predictive_accuracy(X, y, beta) == 1.0


def test_cov_error_whitened_is_affine_invariant():
    rng = np.random.default_rng(3)
    d = 4
    A = rng.normal(size=(d, d))
    Sigma = A @ A.T + np.eye(d)
    S_hat = np.cov(rng.multivariate_normal(np.zeros(d), Sigma, size=50).T)
    B = rng.normal(size=(d, d))  # invertible with probability one
    assert cov_error_whitened(Sigma, Sigma) == pytest.approx(0.0, abs=1e-10)
    assert cov_error_whitened(B @ S_hat @ B.T, B @ Sigma @ B.T) == pytest.approx(
        cov_error_whitened(S_hat, Sigma), rel=1e-8
    )
    # Scaling the whole covariance by c gives |c - 1| * sqrt(d).
    assert cov_error_whitened(2.0 * Sigma, Sigma) == pytest.approx(np.sqrt(d), rel=1e-10)
