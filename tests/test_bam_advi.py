"""Tests for Batch-and-Match, the BaM-SVGD pipeline and the ADVI baseline."""

import numpy as np
import pytest

from bamsvgd import bam_step, bam_svgd, run_advi, run_bam
from bamsvgd.metrics import cov_error_whitened


def gaussian_target(d, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d))
    Sigma = A @ A.T + 0.5 * np.eye(d)
    mu = rng.normal(size=d)
    Si = np.linalg.inv(Sigma)
    return mu, Sigma, (lambda x: -(x - mu) @ Si)


@pytest.mark.parametrize("d", [2, 5, 10])
def test_bam_recovers_gaussian_target(d):
    """For a Gaussian target the score is affine, so with B > d BaM converges to it exactly."""
    mu, Sigma, score = gaussian_target(d)
    res = run_bam(
        score, np.zeros(d), np.eye(d), 100, 2 * d + 10, (2 * d + 10) * d, np.random.default_rng(1)
    )
    assert np.linalg.norm(res.Sigma - Sigma) / np.linalg.norm(Sigma) < 1e-8
    assert np.linalg.norm(res.mu - mu) < 1e-8


def test_bam_target_is_fixed_point():
    mu, Sigma, score = gaussian_target(3)
    mu1, S1 = bam_step(mu, Sigma, score, 20, 10.0, np.random.default_rng(0))
    np.testing.assert_allclose(mu1, mu, atol=1e-10)
    np.testing.assert_allclose(S1, Sigma, atol=1e-10)


def test_bam_covariance_stays_symmetric_positive_definite():
    _, _, score = gaussian_target(4)
    res = run_bam(
        score, np.zeros(4), np.eye(4), 30, 8, 0.5, np.random.default_rng(0), record_history=True
    )
    for S in res.Sigma_hist:
        np.testing.assert_array_equal(S, S.T)
        assert np.linalg.eigvalsh(S).min() > 0


def test_bam_schedule_and_bookkeeping():
    _, _, score = gaussian_target(2)
    a = run_bam(
        score, np.zeros(2), np.eye(2), 10, 5, 3.0, np.random.default_rng(0), record_history=True
    )
    b = run_bam(score, np.zeros(2), np.eye(2), 10, 5, lambda t: 3.0, np.random.default_rng(0))
    np.testing.assert_array_equal(a.Sigma, b.Sigma)
    assert a.n_grads == 50
    assert a.mu_hist.shape == (11, 2) and a.Sigma_hist.shape == (11, 2, 2)
    assert b.mu_hist is None


def test_bam_svgd_pipeline():
    mu, Sigma, score = gaussian_target(3)
    res = bam_svgd(
        score,
        dim=3,
        n_particles=200,
        bam_iters=30,
        bam_batch_size=20,
        bam_lambda=60.0,
        svgd_iters=100,
        step_size=0.1,
        rng_bam=np.random.default_rng(0),
        rng_init=np.random.default_rng(1),
    )
    assert res.X.shape == (200, 3)
    assert res.n_grads == 30 * 20 + 100 * 200
    np.testing.assert_allclose(res.Sigma_star, Sigma, rtol=1e-6)
    S_hat = np.cov(res.X.T, bias=True)
    assert np.linalg.norm(S_hat - Sigma) / np.linalg.norm(Sigma) < 0.15
    assert np.linalg.norm(res.X.mean(0) - mu) < 0.15 * np.sqrt(np.trace(Sigma))


def test_advi_recovers_diagonal_gaussian():
    mu = np.array([1.0, -2.0, 0.5])
    var = np.array([0.5, 2.0, 1.0])
    res = run_advi(lambda x: -(x - mu) / var, 3, 5000, 1e-2, np.random.default_rng(0))
    np.testing.assert_allclose(res.mu, mu, atol=0.2)
    np.testing.assert_allclose(res.sigma**2, var, rtol=0.25)
    assert res.n_grads == 5000


@pytest.mark.parametrize("rotate", [False, True])
def test_bam_svgd_error_is_invariant_to_conditioning(rotate):
    """Affine invariance: on N(0, Sigma) the whitened covariance error of BaM-SVGD
    does not depend on the condition number of Sigma (BaM recovers Sigma to machine
    precision, and the whitened SVGD stage is then the same for every Sigma)."""
    Q, _ = np.linalg.qr(np.random.default_rng(7).normal(size=(2, 2)))
    errors = []
    for kappa in [1.0, 1e3, 1e6]:
        Sigma = np.diag([1.0, 1.0 / kappa])
        if rotate:
            Sigma = Q @ Sigma @ Q.T
        P = np.linalg.inv(Sigma)
        res = bam_svgd(
            lambda x, P=P: -(x @ P),
            dim=2,
            n_particles=100,
            bam_iters=50,
            bam_batch_size=20,
            bam_lambda=40.0,
            svgd_iters=40,
            step_size=0.3,
            rng_bam=np.random.default_rng(0),
            rng_init=np.random.default_rng(1),
            init_jitter=1e-12,
        )
        errors.append(cov_error_whitened(np.cov(res.X.T, bias=True), Sigma))
    np.testing.assert_allclose(errors, errors[0], rtol=1e-5)


def test_bam_svgd_warmup_starts_at_bam_mu0():
    """With no warm-up iterations, the BaM fit is the starting Gaussian N(bam_mu0, I)."""
    mu0 = np.array([2.0, -1.0])
    res = bam_svgd(
        lambda x: -x,
        dim=2,
        n_particles=10,
        bam_iters=0,
        bam_batch_size=5,
        bam_lambda=10.0,
        svgd_iters=0,
        step_size=0.1,
        rng_bam=np.random.default_rng(0),
        rng_init=np.random.default_rng(1),
        bam_mu0=mu0,
    )
    np.testing.assert_array_equal(res.mu_star, mu0)
    np.testing.assert_array_equal(res.Sigma_star, np.eye(2))
