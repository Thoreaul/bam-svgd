"""Tests for the HMC reference sampler and its convergence diagnostics."""

import numpy as np

from bamsvgd.hmc import effective_sample_size, run_hmc, split_rhat


def gaussian_log_prob_and_grad(Sigma):
    P = np.linalg.inv(Sigma)

    def f(x):
        g = -(x @ P)
        return 0.5 * np.sum(x * g, axis=-1), g

    return f


def test_hmc_recovers_correlated_gaussian_moments():
    rng = np.random.default_rng(0)
    d = 5
    A = rng.normal(size=(d, d))
    Sigma = A @ A.T + d * np.eye(d)
    res = run_hmc(
        gaussian_log_prob_and_grad(Sigma),
        rng.normal(size=(4, d)),
        n_warmup=500,
        n_samples=1500,
        inv_mass=Sigma,
        rng=rng,
    )
    draws = res.samples.reshape(-1, d)
    assert 0.6 < res.accept_rate < 0.95
    assert split_rhat(res.samples).max() < 1.01
    sd = np.sqrt(np.diag(Sigma))
    np.testing.assert_allclose(draws.mean(0) / sd, 0.0, atol=0.1)
    np.testing.assert_allclose(np.cov(draws.T), Sigma, rtol=0.15, atol=0.15 * sd.max() ** 2)


def test_split_rhat_and_ess_on_iid_draws():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(4, 2000, 3))
    np.testing.assert_allclose(split_rhat(x), 1.0, atol=0.01)
    ess = effective_sample_size(x)
    assert np.all(ess > 0.7 * 8000) and np.all(ess < 1.3 * 8000)


def test_split_rhat_flags_chains_in_different_places():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(4, 1000, 1))
    x[0] += 5.0
    assert split_rhat(x)[0] > 1.5
