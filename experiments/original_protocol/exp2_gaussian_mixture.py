"""Original course-project protocol. Experiment 2: a multimodal (non-Gaussian) target.

Target: equal-weight 2D mixture of N((-2,0), I), N((0,0), I), N((2,0), I).

Methods (n = 100 particles, SVGD step size 0.1):
  * SVGD-vanilla         50 SVGD steps from N(0, I)
  * BaM-alone            250 BaM steps (B = 20, lambda = B d), then 100 iid samples
  * BaM-init-only-SVGD   50 BaM steps, particles drawn from the BaM Gaussian, then
                         40 *vanilla* SVGD steps (ablation: initialisation only)
  * BaM-SVGD             50 BaM steps + 40 BaM-preconditioned SVGD steps

The ablation shares its BaM warm-up and initial particles with BaM-SVGD, so
the two differ only in the SVGD kernel / preconditioner.

Hypotheses:
  H4  BaM-alone smooths over the modes (higher sliced W2 than SVGD-based methods).
  H5  Vanilla SVGD over-concentrates on the central mode.
  H6  BaM-SVGD recovers the three modes, and the preconditioner helps beyond
      the initialisation (BaM-SVGD < BaM-init-only-SVGD in sliced W2).

Failure case. The script then repeats the comparison on a two-component
mixture with modes at (+-4, 0). There BaM locks onto a single mode, and
BaM-SVGD, initialised from and preconditioned by that fit, inherits the
failure, whereas vanilla SVGD from N(0, I) covers both modes.

This script reproduces the numbers of the original notebooks exactly. It
keeps that study's design choices, including a Mahalanobis kernel twice as wide
as the Euclidean one (``KERNEL_WIDTH_FACTOR = 2``) and untuned step sizes; the
revised comparison is in ``experiments/exp2_mixtures.py``.

Usage:
    python -m experiments.original_protocol.exp2_gaussian_mixture [--out DIR]
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from bamsvgd import bam_svgd, run_bam, run_svgd
from bamsvgd.metrics import mixture_metrics, mode_coverage, mode_fractions, sliced_w2
from bamsvgd.targets import GaussianMixture, collinear_gmm
from experiments._common import (
    display_path,
    output_dir,
    plt,
    save_json,
    savefig,
    start_log,
    stop_log,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
KERNEL_WIDTH_FACTOR = 2.0  # original study: exp(-r^2 / 2h) for the Mahalanobis kernel
D = 2
N_PARTICLES = 100
SEEDS = list(range(10))
STEP_SIZE = 0.1
BAM_BATCH = 20
BAM_LAMBDA = BAM_BATCH * D
T_SVGD_BASELINE = 50
T_BAM_ALONE = 250
T_BAM_WARMUP = 50
T_SVGD_AFTER_WARMUP = 40
INIT_JITTER = 1e-8
N_REFERENCE = 5000
REFERENCE_SEED = 999
SEED_OFFSET_BAM_SAMPLES = 10_000
SEED_OFFSET_BAM_SVGD_INIT = 20_000
FAR_SEPARATION = 4.0  # failure case: two modes at (-4, 0) and (4, 0)

METHOD_ORDER = ["SVGD-vanilla", "BaM-alone", "BaM-init-only-SVGD", "BaM-SVGD"]
COLORS = {
    "SVGD-vanilla": "#d62728",
    "BaM-alone": "#2ca02c",
    "BaM-init-only-SVGD": "#9467bd",
    "BaM-SVGD": "#1f77b4",
}


def run_method(name, gmm, seed):
    """Run one method. Returns final particles X and the SVGD history X_hist."""
    score = gmm.score
    hist = []

    def record(t, X):
        hist.append(X.copy())

    if name == "SVGD-vanilla":
        X0 = np.random.default_rng(seed).standard_normal((N_PARTICLES, D))
        hist.append(X0.copy())
        X = run_svgd(score, X0, T_SVGD_BASELINE, STEP_SIZE, callback=record)
        return dict(X=X, X_hist=np.array(hist), n_grads=T_SVGD_BASELINE * N_PARTICLES)

    if name == "BaM-alone":
        res = run_bam(
            score,
            np.zeros(D),
            np.eye(D),
            T_BAM_ALONE,
            BAM_BATCH,
            BAM_LAMBDA,
            np.random.default_rng(seed),
        )
        rng = np.random.default_rng(seed + SEED_OFFSET_BAM_SAMPLES)
        L = np.linalg.cholesky(res.Sigma + INIT_JITTER * np.eye(D))
        X = res.mu + rng.standard_normal((N_PARTICLES, D)) @ L.T
        return dict(X=X, X_hist=X[None], n_grads=res.n_grads, mu_star=res.mu, Sigma_star=res.Sigma)

    if name == "BaM-init-only-SVGD":
        warm = run_bam(
            score,
            np.zeros(D),
            np.eye(D),
            T_BAM_WARMUP,
            BAM_BATCH,
            BAM_LAMBDA,
            np.random.default_rng(seed),
        )
        rng = np.random.default_rng(seed + SEED_OFFSET_BAM_SVGD_INIT)
        L = np.linalg.cholesky(warm.Sigma + INIT_JITTER * np.eye(D))
        X0 = warm.mu + rng.standard_normal((N_PARTICLES, D)) @ L.T
        hist.append(X0.copy())
        X = run_svgd(score, X0, T_SVGD_AFTER_WARMUP, STEP_SIZE, callback=record)
        return dict(
            X=X,
            X_hist=np.array(hist),
            n_grads=warm.n_grads + T_SVGD_AFTER_WARMUP * N_PARTICLES,
            mu_star=warm.mu,
            Sigma_star=warm.Sigma,
        )

    if name == "BaM-SVGD":
        res = bam_svgd(
            score,
            kernel_width_factor=KERNEL_WIDTH_FACTOR,
            dim=D,
            n_particles=N_PARTICLES,
            bam_iters=T_BAM_WARMUP,
            bam_batch_size=BAM_BATCH,
            bam_lambda=BAM_LAMBDA,
            svgd_iters=T_SVGD_AFTER_WARMUP,
            step_size=STEP_SIZE,
            rng_bam=np.random.default_rng(seed),
            rng_init=np.random.default_rng(seed + SEED_OFFSET_BAM_SVGD_INIT),
            init_jitter=INIT_JITTER,
            callback=record,
        )
        return dict(
            X=res.X,
            X_hist=np.array([res.X0] + hist),
            n_grads=res.n_grads,
            mu_star=res.mu_star,
            Sigma_star=res.Sigma_star,
        )

    raise ValueError(name)


def main(out_override=None):
    out = output_dir("original_protocol/exp2", out_override)
    tee = start_log(out)
    summary = {}
    try:
        gmm = collinear_gmm(separation=2.0, mode_var=1.0)
        mu_mm, Sigma_mm = gmm.moment_matched_gaussian()
        print("Target: collinear 3-mode GMM, separation 2, unit-covariance modes")
        print(f"Moment-matched Gaussian: mean {mu_mm}, covariance\n{Sigma_mm}")
        ev = np.linalg.eigvalsh(Sigma_mm)
        print(f"  eigenvalues {ev.round(2)}, anisotropy {ev.max() / ev.min():.2f}")

        # BaM on a non-Gaussian target (100 iterations, seed 0)
        res = run_bam(
            gmm.score, np.zeros(D), np.eye(D), 100, BAM_BATCH, BAM_LAMBDA, np.random.default_rng(0)
        )
        rel = np.linalg.norm(res.Sigma - Sigma_mm, "fro") / np.linalg.norm(Sigma_mm, "fro")
        print("\nBaM fit after 100 iterations (seed 0):")
        print(f"  Sigma =\n{res.Sigma.round(3)}")
        print(f"  mu = {res.mu.round(3)}, |mu| = {np.linalg.norm(res.mu):.3f}")
        print(f"  relative Frobenius distance to the moment-matched covariance: {rel:.4f}")
        summary["bam_fit_seed0"] = {
            "mu": res.mu,
            "Sigma": res.Sigma,
            "rel_err_vs_moment_matched": rel,
        }

        reference = gmm.sample(N_REFERENCE, np.random.default_rng(REFERENCE_SEED))

        # ---------------- Smoke test ----------------
        print("\nSmoke test (seed 0)")
        print(f"{'method':<22s}  mode_cov  mode_fracs              entropy  sliced_W2  avg_log_lik")
        smoke = {}
        for name in METHOD_ORDER:
            m = mixture_metrics(run_method(name, gmm, 0)["X"], gmm.means, gmm.log_prob, reference)
            smoke[name] = m
            print(
                f"{name:<22s}  {m['mode_coverage']:>5d}/3  {np.round(m['mode_fractions'], 2)}    "
                f"{m['mode_entropy']:.3f}    {m['sliced_w2']:.3f}     {m['avg_log_lik']:.3f}"
            )
        summary["smoke_test_seed0"] = smoke

        # ---------------- Full experiment ----------------
        print(f"\nFull experiment: {len(METHOD_ORDER)} methods x {len(SEEDS)} seeds")
        results = {}
        t0 = time.time()
        for name in METHOD_ORDER:
            runs = []
            for s in SEEDS:
                r = run_method(name, gmm, s)
                r["metrics"] = mixture_metrics(r["X"], gmm.means, gmm.log_prob, reference)
                runs.append(r)
            results[name] = runs
            print(f"{name:<22s} done ({time.time() - t0:.1f}s elapsed)")

        print(
            f"\n{'method':<22s}  mode_cov (med/3)   even-split (entropy/ln3)    sliced_W2          avg_log_lik"
        )
        print("-" * 110)
        table = {}
        for name in METHOD_ORDER:
            ms = [r["metrics"] for r in results[name]]
            cov = np.array([m["mode_coverage"] for m in ms])
            ent = np.array([m["mode_entropy"] for m in ms]) / np.log(3)
            w2 = np.array([m["sliced_w2"] for m in ms])
            ll = np.array([m["avg_log_lik"] for m in ms])
            print(
                f"{name:<22s}  {int(np.median(cov)):>2d}/3  ({cov.min()}-{cov.max()})   "
                f"{ent.mean():.3f} ± {ent.std():.3f}              "
                f"{w2.mean():.3f} ± {w2.std():.3f}     {ll.mean():.3f} ± {ll.std():.3f}"
            )
            table[name] = {
                "mode_coverage": cov,
                "entropy_normalised_mean": ent.mean(),
                "entropy_normalised_std": ent.std(),
                "sliced_w2_mean": w2.mean(),
                "sliced_w2_std": w2.std(),
                "avg_log_lik_mean": ll.mean(),
                "avg_log_lik_std": ll.std(),
                "sliced_w2_per_seed": w2,
            }
        print("(mean ± std over seeds; std is the population std, ddof = 0)")
        summary["full"] = table

        # ---------------- Failure case: two well-separated modes ----------------
        far = GaussianMixture(
            means=np.array([[-FAR_SEPARATION, 0.0], [FAR_SEPARATION, 0.0]]),
            covs=np.array([np.eye(2), np.eye(2)]),
            weights=np.array([0.5, 0.5]),
        )
        print(f"\nFailure case: two modes at (+-{FAR_SEPARATION:g}, 0), unit covariance")
        print("BaM fit after 100 iterations:")
        bam_far = []
        for s in range(5):
            r = run_bam(
                far.score,
                np.zeros(D),
                np.eye(D),
                100,
                BAM_BATCH,
                BAM_LAMBDA,
                np.random.default_rng(s),
            )
            ev = np.linalg.eigvalsh(r.Sigma)
            bam_far.append({"mu": r.mu, "Sigma_eigvals": ev})
            print(f"  seed={s}: mu = {r.mu.round(2)}, Sigma eigenvalues = {ev.round(2)}")
        _, S_mm = far.moment_matched_gaussian()
        print(
            print(
                f"  (moment-matched Gaussian: mu = (0, 0), Sigma = diag({S_mm[0, 0]:g}, {S_mm[1, 1]:g}))"
            )
        )

        ref_far = far.sample(N_REFERENCE, np.random.default_rng(REFERENCE_SEED))
        results_far = {name: [run_method(name, far, s) for s in SEEDS] for name in METHOD_ORDER}
        far_table = {}
        for name in METHOD_ORDER:
            Xs = [r["X"] for r in results_far[name]]
            w2 = np.array([sliced_w2(X, ref_far) for X in Xs])
            fr = np.mean([mode_fractions(X, far.means) for X in Xs], axis=0)
            cov = np.array([mode_coverage(X, far.means, radius=2.0, n_min=5) for X in Xs])
            print(
                f"{name:<22s}: mode_cov = {int(np.median(cov))}/2,  "
                f"sliced_W2 = {w2.mean():.3f} ± {w2.std():.3f},  fractions = {fr.round(2)}"
            )
            far_table[name] = {
                "mode_coverage": cov,
                "sliced_w2_mean": w2.mean(),
                "sliced_w2_std": w2.std(),
                "mean_mode_fractions": fr,
            }
        summary["failure_case_sep4"] = {"bam_fits": bam_far, "methods": far_table}
        save_json(summary, out / "metrics.json")

        figure_2a(results, gmm, out)
        figure_2b(results, out)
        figure_2c(results, gmm, out)
        figure_2d(results, gmm, results_far, far, out)
        print(f"\nFigures and metrics written to {display_path(out)}")
    finally:
        stop_log(tee)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _density_grid(gmm, xlim=(-5, 5), ylim=(-3, 3)):
    XX, YY = np.meshgrid(np.linspace(*xlim, 150), np.linspace(*ylim, 80))
    P = np.exp(gmm.log_prob(np.stack([XX.ravel(), YY.ravel()], axis=1))).reshape(XX.shape)
    return XX, YY, P


def _panel(ax, X, gmm, grid, color, xlim=(-5, 5), ylim=(-3, 3)):
    ax.contourf(*grid, levels=10, cmap="Blues", alpha=0.6)
    ax.scatter(X[:, 0], X[:, 1], s=15, c=color, alpha=0.8, edgecolors="k", linewidths=0.3)
    ax.scatter(gmm.means[:, 0], gmm.means[:, 1], marker="x", c="red", s=100, linewidths=2.5)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")


def figure_2a(results, gmm, out, seeds=(0, 3, 7)):
    grid = _density_grid(gmm)
    fig, axes = plt.subplots(4, 3, figsize=(13, 14))
    for i, name in enumerate(METHOD_ORDER):
        for j, s in enumerate(seeds):
            _panel(axes[i, j], results[name][s]["X"], gmm, grid, COLORS[name])
            if i == 0:
                axes[i, j].set_title(f"seed = {s}")
            if j == 0:
                axes[i, j].set_ylabel(name, fontsize=10)
    fig.suptitle(
        "Figure 2a: 100-particle approximations for three seeds (red x = mode centres)", y=0.995
    )
    fig.tight_layout()
    savefig(fig, out / "fig2a_particle_grid.png")


def figure_2b(results, out):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    ax = axes[0]
    w = 0.2
    for i, name in enumerate(METHOD_ORDER):
        cov = np.array([r["metrics"]["mode_coverage"] for r in results[name]])
        ax.bar(
            np.arange(4) + i * w - 1.5 * w,
            [(cov == k).sum() for k in range(4)],
            width=w,
            color=COLORS[name],
            label=name,
            alpha=0.85,
            edgecolor="k",
            linewidth=0.5,
        )
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(["0 modes", "1 mode", "2 modes", "3 modes"])
    ax.set_ylabel(f"# seeds (out of {len(SEEDS)})")
    ax.set_title("Mode coverage")
    ax.legend(fontsize=8)

    ax = axes[1]
    tv = [
        0.5
        * np.abs(np.array([r["metrics"]["mode_fractions"] for r in results[n]]) - 1 / 3).sum(axis=1)
        for n in METHOD_ORDER
    ]
    bp = ax.boxplot(
        tv, positions=np.arange(len(METHOD_ORDER)), widths=0.5, patch_artist=True, showmeans=True
    )
    for patch, name in zip(bp["boxes"], METHOD_ORDER):
        patch.set_facecolor(COLORS[name])
        patch.set_alpha(0.65)
    ax.set_xticks(np.arange(len(METHOD_ORDER)))
    ax.set_xticklabels([n.replace("-", "\n") for n in METHOD_ORDER], fontsize=8)
    ax.set_ylabel("TV distance from uniform (1/3, 1/3, 1/3)")
    ax.set_title("Mode balance across seeds (lower = more balanced)")
    ax.set_ylim(-0.02, 0.75)
    fig.suptitle(
        "Figure 2b: how evenly does each method split particles across the three modes?", y=1.02
    )
    fig.tight_layout()
    savefig(fig, out / "fig2b_mode_summary.png")


def figure_2c(results, gmm, out, seed=0, iters=(0, 5, 15, 40)):
    grid = _density_grid(gmm, (-9, 9), (-4, 4))
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for i, name in enumerate(["BaM-init-only-SVGD", "BaM-SVGD"]):
        for j, t in enumerate(iters):
            _panel(
                axes[i, j],
                results[name][seed]["X_hist"][t],
                gmm,
                grid,
                COLORS[name],
                (-9, 9),
                (-4, 4),
            )
            if i == 0:
                axes[i, j].set_title("init (after warm-up)" if t == 0 else f"SVGD iter {t}")
            if j == 0:
                axes[i, j].set_ylabel(name, fontsize=10)
    fig.suptitle(
        f"Figure 2c: particle evolution from the same initialisation (seed {seed})\n"
        "the two rows differ only in the SVGD kernel / preconditioner",
        y=0.99,
    )
    fig.tight_layout()
    savefig(fig, out / "fig2c_evolution.png")


def figure_2d(results, gmm, results_far, far, out, seed=0):
    grid_near = _density_grid(gmm)
    grid_far = _density_grid(far, (-8, 8), (-4, 4))
    fig, axes = plt.subplots(2, 4, figsize=(16, 5.6))
    for j, name in enumerate(METHOD_ORDER):
        _panel(axes[0, j], results[name][seed]["X"], gmm, grid_near, COLORS[name])
        _panel(
            axes[1, j], results_far[name][seed]["X"], far, grid_far, COLORS[name], (-8, 8), (-4, 4)
        )
        axes[0, j].set_title(name, fontsize=9)
    axes[0, 0].set_ylabel("separation 2\n(BaM fits a wide Gaussian)", fontsize=9)
    axes[1, 0].set_ylabel("separation 4\n(BaM locks onto one mode)", fontsize=9)
    fig.suptitle(
        f"Figure 2d: where BaM-SVGD breaks down (seed {seed})\n"
        "when the BaM warm-up collapses onto one mode, BaM-SVGD inherits the failure",
        y=1.0,
    )
    fig.tight_layout()
    savefig(fig, out / "fig2d_failure_case.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--out", default=None, help="output directory (default: results/original_protocol/exp2)"
    )
    main(p.parse_args().out)
