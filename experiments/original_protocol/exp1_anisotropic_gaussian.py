"""Original course-project protocol. Experiment 1: ill-conditioned 2D Gaussian targets.

Target: N(0, Sigma) with Sigma = R(pi/6) diag(1, 1/kappa) R(pi/6)^T and
kappa in {1, 10, 100, 1000}.

Methods (all with a budget of 5000 score evaluations, n = 100 particles):
  * SVGD-vanilla            50 SVGD steps, RBF kernel, eps = 0.05, init N(0, I)
  * SVGD-empirical-precond  50 SVGD steps preconditioned by the particles'
                            own covariance (refreshed every 5 steps)
  * BaM-alone               250 BaM steps (B = 20, lambda = B d), then 100
                            iid samples from the fitted Gaussian
  * BaM-SVGD                50 BaM steps + 40 preconditioned SVGD steps

Hypotheses:
  H1  vanilla SVGD degrades as kappa grows; preconditioned variants do not.
  H2  BaM-SVGD beats SVGD preconditioned by the empirical particle covariance.
  H3  BaM-SVGD's particle covariance is more accurate than BaM-alone's iid samples.

This script reproduces the numbers of the original notebooks exactly. It
keeps that study's design choices, including a Mahalanobis kernel twice as wide
as the Euclidean one (``KERNEL_WIDTH_FACTOR = 2``) and untuned step sizes; the
revised comparison is in ``experiments/exp1_conditioning.py``.

Usage:
    python -m experiments.original_protocol.exp1_anisotropic_gaussian [--out DIR]
"""

from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
from scipy.linalg import LinAlgWarning

from bamsvgd import bam_svgd, run_bam, run_empirical_precond_svgd, run_svgd
from bamsvgd.bam import bam_step
from bamsvgd.metrics import cov_rel_error, empirical_moments, gaussian_fit_metrics
from bamsvgd.targets import anisotropic_gaussian_cov, gaussian_score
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
KAPPAS = [1.0, 10.0, 100.0, 1000.0]
SEEDS = list(range(10))
STEP_SIZE = 0.05
BAM_BATCH = 20
BAM_LAMBDA = BAM_BATCH * D  # constant lambda = B d (Cai et al., 2024)
T_SVGD_BASELINE = 50
T_BAM_ALONE = 250
T_BAM_WARMUP = 50
T_SVGD_AFTER_WARMUP = 40
DIVERGENCE_THRESHOLD = 10.0  # cov_rel_err above this counts as diverged
SEED_OFFSET_BAM_SAMPLES = 10_000
SEED_OFFSET_BAM_SVGD_INIT = 20_000

METHOD_ORDER = ["SVGD-vanilla", "SVGD-empirical-precond", "BaM-alone", "BaM-SVGD"]
COLORS = {
    "SVGD-vanilla": "#d62728",
    "SVGD-empirical-precond": "#ff7f0e",
    "BaM-alone": "#2ca02c",
    "BaM-SVGD": "#1f77b4",
}


# ---------------------------------------------------------------------------
# Method runners. Each returns X (final particles), the trajectory of
# (mean, covariance) used for Figure 1b, and the number of score evaluations.
# ---------------------------------------------------------------------------
class _MomentRecorder:
    def __init__(self, X0):
        mu, S = empirical_moments(X0)
        self.mu, self.Sigma = [mu], [S]

    def __call__(self, t, X):
        mu, S = empirical_moments(X)
        self.mu.append(mu)
        self.Sigma.append(S)


def run_method(name, score, seed, snapshot_iters=()):
    """Run one method with the seeding convention of the original study."""
    snaps = {}

    def snap(t, X):
        if t in snapshot_iters:
            snaps[t] = X.copy()

    if name in ("SVGD-vanilla", "SVGD-empirical-precond"):
        X0 = np.random.default_rng(seed).standard_normal((N_PARTICLES, D))
        rec = _MomentRecorder(X0)
        snap(0, X0)

        def cb(t, X):
            rec(t, X)
            snap(t, X)

        if name == "SVGD-vanilla":
            X = run_svgd(score, X0, T_SVGD_BASELINE, STEP_SIZE, callback=cb)
        else:
            X = run_empirical_precond_svgd(
                score, X0, T_SVGD_BASELINE, STEP_SIZE, width_factor=KERNEL_WIDTH_FACTOR, callback=cb
            )
        return dict(
            X=X,
            mu_hist=np.array(rec.mu),
            Sigma_hist=np.array(rec.Sigma),
            n_grads=T_SVGD_BASELINE * N_PARTICLES,
            snapshots=snaps,
        )

    if name == "BaM-alone":
        res = run_bam(
            score,
            np.zeros(D),
            np.eye(D),
            T_BAM_ALONE,
            BAM_BATCH,
            BAM_LAMBDA,
            np.random.default_rng(seed),
            record_history=True,
        )
        rng = np.random.default_rng(seed + SEED_OFFSET_BAM_SAMPLES)
        X = res.mu + rng.standard_normal((N_PARTICLES, D)) @ np.linalg.cholesky(res.Sigma).T
        return dict(
            X=X,
            mu_hist=res.mu_hist,
            Sigma_hist=res.Sigma_hist,
            n_grads=res.n_grads,
            snapshots=snaps,
        )

    if name == "BaM-SVGD":
        rec_mu, rec_S = [], []

        def cb(t, X):
            mu, S = empirical_moments(X)
            rec_mu.append(mu)
            rec_S.append(S)
            snap(t, X)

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
            record_bam_history=True,
            callback=cb,
        )
        snaps[0] = res.X0.copy()
        # Trajectory: BaM iterates (mu_t, Sigma_t), then SVGD particle moments.
        mu_hist = np.concatenate([res.bam.mu_hist, np.array(rec_mu)])
        Sigma_hist = np.concatenate([res.bam.Sigma_hist, np.array(rec_S)])
        return dict(
            X=res.X, mu_hist=mu_hist, Sigma_hist=Sigma_hist, n_grads=res.n_grads, snapshots=snaps
        )

    raise ValueError(name)


def run_method_safe(name, score, seed):
    """Run a method; numerical blow-ups are recorded as diverged runs."""
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            r = run_method(name, score, seed)
        if not np.all(np.isfinite(r["X"])):
            raise FloatingPointError("particles contain NaN/Inf")
        r["failed"] = False
        return r
    except (np.linalg.LinAlgError, FloatingPointError) as e:
        print(f"   [diverged] {name} seed={seed}: {type(e).__name__}: {e}")
        return dict(
            X=np.full((N_PARTICLES, D), np.nan),
            mu_hist=np.full((2, D), np.nan),
            Sigma_hist=np.full((2, D, D), np.nan),
            n_grads=0,
            failed=True,
        )


# ---------------------------------------------------------------------------
# Trajectory helpers (Figure 1b and the H3 table)
# ---------------------------------------------------------------------------
def cov_error_trajectory(Sigma_hist, Sigma_true):
    """Relative cov error of each recorded covariance; values > 1e3 become NaN."""
    errs = np.array([cov_rel_error(S, Sigma_true) for S in Sigma_hist])
    errs[~np.isfinite(errs) | (errs > 1e3)] = np.nan
    return errs


def bam_trajectory_as_particles(mu_hist, Sigma_hist, Sigma_true, seed=42):
    """Cov error of n particles from each BaM iterate, using one fixed set of N(0, I) draws.

    Puts BaM iterates on the same scale as SVGD particles (a 100-particle
    empirical covariance) without adding fresh Monte Carlo noise per step.
    """
    Z = np.random.default_rng(seed).standard_normal((N_PARTICLES, D))
    errs = []
    for mu, S in zip(mu_hist, Sigma_hist):
        try:
            X = mu + Z @ np.linalg.cholesky(S + 1e-12 * np.eye(D)).T
            v = cov_rel_error(empirical_moments(X)[1], Sigma_true)
        except np.linalg.LinAlgError:
            v = np.nan
        errs.append(v if np.isfinite(v) else np.nan)
    return np.array(errs)


def grads_axis(name, length):
    """Cumulative score evaluations at each recorded iterate."""
    if name in ("SVGD-vanilla", "SVGD-empirical-precond"):
        return np.arange(length) * N_PARTICLES
    if name == "BaM-alone":
        return np.arange(length) * BAM_BATCH
    warm = np.arange(T_BAM_WARMUP + 1) * BAM_BATCH
    svgd = warm[-1] + np.arange(1, length - T_BAM_WARMUP) * N_PARTICLES
    return np.concatenate([warm, svgd])[:length]


def particle_scale_trajectory(name, run, Sigma_true):
    if name in ("SVGD-vanilla", "SVGD-empirical-precond"):
        return cov_error_trajectory(run["Sigma_hist"], Sigma_true)
    if name == "BaM-alone":
        return bam_trajectory_as_particles(run["mu_hist"], run["Sigma_hist"], Sigma_true)
    k = T_BAM_WARMUP + 1
    return np.concatenate(
        [
            bam_trajectory_as_particles(run["mu_hist"][:k], run["Sigma_hist"][:k], Sigma_true),
            cov_error_trajectory(run["Sigma_hist"][k:], Sigma_true),
        ]
    )


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------
def robust_stats(values):
    """Median and IQR over non-diverged runs, plus the diverged fraction."""
    arr = np.asarray(values, dtype=float)
    diverged = ~np.isfinite(arr) | (arr > DIVERGENCE_THRESHOLD)
    ok = arr[~diverged]
    if ok.size == 0:
        return np.nan, np.nan, float(diverged.mean())
    return (
        float(np.median(ok)),
        float(np.percentile(ok, 75) - np.percentile(ok, 25)),
        float(diverged.mean()),
    )


def main(out_override=None):
    out = output_dir("original_protocol/exp1", out_override)
    tee = start_log(out)
    summary = {}
    try:
        # ---------------- Smoke test ----------------
        Sigma_true = anisotropic_gaussian_cov(100.0)
        score = gaussian_score(Sigma_true)
        print("Smoke test, kappa = 100, seed 0")
        print(f"{'method':<28s}  cov_err   mean_err   minor_sd/true   n_grads")
        smoke = {}
        for name in METHOD_ORDER:
            r = run_method(name, score, 0)
            m = gaussian_fit_metrics(r["X"], Sigma_true)
            smoke[name] = m
            print(
                f"{name:<28s}  {m['cov_rel_err']:.3f}     {m['mean_err']:.3f}      "
                f"{m['minor_sd_ratio']:.3f}           {r['n_grads']}"
            )
        summary["smoke_test_kappa100_seed0"] = smoke

        # ---------------- Full sweep ----------------
        print(f"\nSweep: {len(METHOD_ORDER)} methods x {len(KAPPAS)} kappas x {len(SEEDS)} seeds")
        results = {}
        t0 = time.time()
        for kappa in KAPPAS:
            Sigma_true = anisotropic_gaussian_cov(kappa)
            score = gaussian_score(Sigma_true)
            for name in METHOD_ORDER:
                runs = []
                for s in SEEDS:
                    r = run_method_safe(name, score, s)
                    with warnings.catch_warnings():
                        # Runs that blew up to huge-but-finite values give singular
                        # matrix square roots in W2; they are flagged as diverged anyway.
                        warnings.simplefilter("ignore", LinAlgWarning)
                        r["metrics"] = gaussian_fit_metrics(r["X"], Sigma_true)
                    runs.append(r)
                results[(kappa, name)] = runs
            print(f"kappa={kappa:7.1f} done ({time.time() - t0:.1f}s elapsed)")

        print(
            f"\n{'kappa':>6s}  {'method':<26s}   {'cov_err (med, IQR)':<22s}   {'div %':>6s}   {'minor_sd/true':>14s}"
        )
        print("-" * 100)
        table = {}
        for kappa in KAPPAS:
            for name in METHOD_ORDER:
                runs = results[(kappa, name)]
                c_med, c_iqr, c_div = robust_stats([r["metrics"]["cov_rel_err"] for r in runs])
                r_med, _, _ = robust_stats([r["metrics"]["minor_sd_ratio"] for r in runs])
                cov_str = f"{c_med:.3f}  (IQR {c_iqr:.3f})" if np.isfinite(c_med) else "diverged"
                sd_str = f"{r_med:.3f}" if np.isfinite(r_med) else "  -  "
                print(
                    f"{kappa:>6.0f}  {name:<26s}   {cov_str:<22s}   {c_div * 100:>5.0f}%   {sd_str:>14s}"
                )
                table[f"kappa={kappa:g}/{name}"] = {
                    "cov_rel_err_median": c_med,
                    "cov_rel_err_iqr": c_iqr,
                    "diverged_fraction": c_div,
                    "minor_sd_ratio_median": r_med,
                    "cov_rel_err_per_seed": [r["metrics"]["cov_rel_err"] for r in runs],
                }
            print()
        summary["sweep"] = table

        # ---------------- H3 table ----------------
        print("H3: score evaluations needed to reach BaM-SVGD's final median cov error")
        print("    (BaM-alone is measured on its iterate covariance Sigma_t, i.e. without")
        print("     the 100-sample Monte Carlo error of its final particle set)\n")
        print(
            f"{'kappa':>8s}  {'target (BaM-SVGD final)':>26s}   {'vanilla':>14s}  {'emp-precond':>14s}  {'BaM-alone':>14s}"
        )
        print("-" * 90)
        h3 = {}
        for kappa in KAPPAS:
            Sigma_true = anisotropic_gaussian_cov(kappa)
            target = float(
                np.median([r["metrics"]["cov_rel_err"] for r in results[(kappa, "BaM-SVGD")]])
            )
            line = f"{kappa:>8.0f}  {target:>26.4f}   "
            h3[f"kappa={kappa:g}"] = {"target": target}
            for name in ["SVGD-vanilla", "SVGD-empirical-precond", "BaM-alone"]:
                costs = []
                for r in results[(kappa, name)]:
                    traj = cov_error_trajectory(r["Sigma_hist"], Sigma_true)
                    hit = np.where(traj <= target)[0]
                    costs.append(grads_axis(name, len(traj))[hit[0]] if hit.size else np.inf)
                finite = [c for c in costs if np.isfinite(c)]
                val = int(np.median(finite)) if finite else None
                line += f"{('never' if val is None else str(val)):>14s}  "
                h3[f"kappa={kappa:g}"][name] = val
            print(line)
        print(
            "\n('never' = not reached within the 5000-evaluation budget; median over seeds that reached it.)"
        )
        summary["h3_grads_to_target"] = h3
        save_json(summary, out / "metrics.json")

        # ---------------- Figures ----------------
        figure_1a(results, out)
        figure_1b(results, out)
        figure_1c(out)
        print(f"\nFigures and metrics written to {display_path(out)}")
    finally:
        stop_log(tee)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def figure_1a(results, out):
    fig, ax = plt.subplots(figsize=(8, 5))
    jitter = dict(zip(METHOD_ORDER, (-0.06, -0.02, 0.02, 0.06)))
    n_diverged_labels = {}
    for name in METHOD_ORDER:
        meds, lo, hi, div = [], [], [], []
        for kappa in KAPPAS:
            raw = np.array([r["metrics"]["cov_rel_err"] for r in results[(kappa, name)]])
            bad = ~np.isfinite(raw) | (raw > DIVERGENCE_THRESHOLD)
            ok = raw[~bad]
            div.append(bad.mean())
            if ok.size:
                meds.append(np.median(ok))
                lo.append(np.percentile(ok, 25))
                hi.append(np.percentile(ok, 75))
            else:
                meds.append(np.nan)
                lo.append(np.nan)
                hi.append(np.nan)
        xs = np.log10(KAPPAS) + jitter[name]
        meds, lo, hi = map(np.array, (meds, lo, hi))
        v = ~np.isnan(meds)
        ax.errorbar(
            xs[v],
            meds[v],
            yerr=[meds[v] - lo[v], hi[v] - meds[v]],
            marker="o",
            lw=2,
            capsize=4,
            color=COLORS[name],
            label=name,
        )
        for x, kappa, frac in zip(xs, KAPPAS, div):
            if frac > 0:
                # Stack the labels of several diverged methods at the same kappa.
                rank = n_diverged_labels.get(kappa, 0)
                n_diverged_labels[kappa] = rank + 1
                y = 5.0 * 0.7**rank
                ax.scatter(x, y, marker="x", s=80, color=COLORS[name], zorder=5)
                ax.text(
                    x - 0.06,
                    y,
                    f"{name}: {int(frac * 100)}% diverged",
                    fontsize=7,
                    ha="right",
                    va="center",
                    color=COLORS[name],
                )
    ax.set_xticks(np.log10(KAPPAS))
    ax.set_xticklabels([f"{int(k)}" for k in KAPPAS])
    ax.set_xlabel(r"Condition number $\kappa$")
    ax.set_ylabel(r"$\|\hat\Sigma - \Sigma\|_F \,/\, \|\Sigma\|_F$")
    ax.set_yscale("log")
    ax.set_ylim(1e-2, 1e1)
    ax.axhline(DIVERGENCE_THRESHOLD, color="gray", linestyle=":", alpha=0.5)
    ax.set_title(
        "Figure 1a: covariance error vs. condition number\n"
        "(median and IQR over 10 seeds; x = fraction of diverged seeds)"
    )
    ax.legend(loc="upper left")
    fig.tight_layout()
    savefig(fig, out / "fig1a_cov_error_vs_kappa.png")


def figure_1b(results, out, kappa=100.0):
    Sigma_true = anisotropic_gaussian_cov(kappa)
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for name in METHOD_ORDER:
        trajs = [particle_scale_trajectory(name, r, Sigma_true) for r in results[(kappa, name)]]
        m = min(len(t) for t in trajs)
        T = np.stack([t[:m] for t in trajs])
        xs = grads_axis(name, m)
        ax.plot(xs, np.nanmedian(T, axis=0), lw=2, color=COLORS[name], label=name)
        ax.fill_between(
            xs,
            np.nanpercentile(T, 25, axis=0),
            np.nanpercentile(T, 75, axis=0),
            color=COLORS[name],
            alpha=0.15,
        )
    warm_end = T_BAM_WARMUP * BAM_BATCH
    ax.axvline(warm_end, color="gray", linestyle=":", alpha=0.7)
    ax.text(warm_end + 50, 1.6, "BaM warm-up ends\n(BaM-SVGD)", fontsize=8, color="gray", va="top")
    ax.set_xlabel("Score evaluations")
    ax.set_ylabel("Relative cov error (n = 100 particles)")
    ax.set_yscale("log")
    ax.set_ylim(5e-2, 3)
    ax.set_title(rf"Figure 1b: trajectories at $\kappa$ = {kappa:.0f} (shaded = IQR over 10 seeds)")
    ax.legend()
    fig.tight_layout()
    savefig(fig, out / "fig1b_trajectories_kappa100.png")


def figure_1c(out, kappa=100.0, seed=0):
    """Particles at four stages of each method (single seed)."""
    Sigma_true = anisotropic_gaussian_cov(kappa)
    score = gaussian_score(Sigma_true)
    panels = {}
    for name in ("SVGD-vanilla", "SVGD-empirical-precond"):
        panels[name] = run_method(name, score, seed, snapshot_iters={0, 10, 25, 50})["snapshots"]
    # BaM-alone: 100 samples from the iterate N(mu_t, Sigma_t) at t = 0, 10, 50, 250.
    rng, rng_s = np.random.default_rng(seed), np.random.default_rng(seed + SEED_OFFSET_BAM_SAMPLES)
    mu, S = np.zeros(D), np.eye(D)
    bam_snaps = {}
    for t in range(T_BAM_ALONE + 1):
        if t > 0:
            mu, S = bam_step(mu, S, score, BAM_BATCH, BAM_LAMBDA, rng)
        if t in (0, 10, 50, 250):
            bam_snaps[t] = (
                mu
                + rng_s.standard_normal((N_PARTICLES, D))
                @ np.linalg.cholesky(S + 1e-8 * np.eye(D)).T
            )
    panels["BaM-alone"] = bam_snaps
    panels["BaM-SVGD"] = run_method("BaM-SVGD", score, seed, snapshot_iters={25, 40})["snapshots"]

    order = {
        "SVGD-vanilla": [(0, "init"), (10, "iter 10"), (25, "iter 25"), (50, "iter 50")],
        "SVGD-empirical-precond": [(0, "init"), (10, "iter 10"), (25, "iter 25"), (50, "iter 50")],
        "BaM-alone": [(0, "BaM init"), (10, "BaM 10"), (50, "BaM 50"), (250, "BaM 250")],
        "BaM-SVGD": [(None, "BaM init"), (0, "warm-up end"), (25, "SVGD 25"), (40, "SVGD 40")],
    }
    panels["BaM-SVGD"][None] = bam_snaps[0]  # same N(0, I) starting point as BaM-alone

    th = np.linspace(0, 2 * np.pi, 200)
    ell = 2 * (np.linalg.cholesky(Sigma_true) @ np.stack([np.cos(th), np.sin(th)]))
    fig, axes = plt.subplots(4, 4, figsize=(13, 13))
    for i, name in enumerate(METHOD_ORDER):
        for j, (key, label) in enumerate(order[name]):
            ax = axes[i, j]
            X = panels[name][key]
            ax.plot(ell[0], ell[1], "k-", lw=1.2, alpha=0.7)
            ax.scatter(X[:, 0], X[:, 1], s=10, alpha=0.6, c=COLORS[name])
            ax.set_xlim(-3, 3)
            ax.set_ylim(-3, 3)
            ax.set_aspect("equal")
            ax.set_title(label, fontsize=9)
            if j == 0:
                ax.set_ylabel(name, fontsize=10)
    fig.suptitle(
        rf"Figure 1c: particles at $\kappa$ = {kappa:.0f}, seed {seed} (black = true 2$\sigma$ contour)",
        y=0.995,
    )
    fig.tight_layout()
    savefig(fig, out / "fig1c_particle_grid.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--out", default=None, help="output directory (default: results/original_protocol/exp1)"
    )
    main(p.parse_args().out)
