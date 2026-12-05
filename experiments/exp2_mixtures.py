"""Experiment 2 (revised protocol): Gaussian-mixture targets.

(a) Flat-topped mixture. Equal-weight mixture of N((-2,0), I), N((0,0), I),
    N((2,0), I). Its density has a single mode (at the origin) and a flat top,
    so it is strongly non-Gaussian but not multimodal.

(b) Separation sweep. Equal-weight mixture of N((-a,0), I) and N((a,0), I) for
    a in {0.5, 1, 1.5, 2, 2.5, 3, 4}; the density is bimodal for a > 1. This
    locates where the BaM warm-up stops fitting a single wide Gaussian and
    collapses onto one mode, and what that does to BaM-SVGD.

Budget: 5,000 score evaluations, n = 100 particles.

Methods: SVGD and SVGD-AdaGrad (init N(0, I)); BaM (250 steps, then 100 iid
samples); BaM-init-only-SVGD (ablation: BaM-SVGD's warm-up and initial
particles, then vanilla SVGD); BaM-SVGD. All SVGD variants share one
implementation and kernel convention; each step size is tuned per target on a
grid with 10 tuning seeds disjoint from the 10 evaluation seeds, minimising the
median sliced Wasserstein-2 distance to 5,000 reference samples.

Usage:
    python -m experiments.exp2_mixtures [--out DIR]
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from bamsvgd import bam_svgd, run_bam, run_preconditioned_svgd
from bamsvgd.metrics import mode_fractions, sliced_w2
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
D = 2
N_PARTICLES = 100
BAM_BATCH = 20
BAM_LAMBDA = BAM_BATCH * D
T_SVGD = 50
T_BAM_ALONE = 250
T_BAM_WARMUP = 50
T_SVGD_AFTER_WARMUP = 40
EVAL_SEEDS = list(range(10))
TUNE_SEEDS = list(range(100, 110))
STEP_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
N_REFERENCE = 5000
REFERENCE_SEED = 999
HALF_SEPARATIONS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]

METHODS = ["SVGD", "SVGD-AdaGrad", "BaM", "BaM-init-only-SVGD", "BaM-SVGD"]
TUNED = [m for m in METHODS if m != "BaM"]
COLORS = {
    "SVGD": "#d62728",
    "SVGD-AdaGrad": "#e377c2",
    "BaM": "#2ca02c",
    "BaM-init-only-SVGD": "#9467bd",
    "BaM-SVGD": "#1f77b4",
}


def two_mode(a: float) -> GaussianMixture:
    return GaussianMixture(
        means=np.array([[-a, 0.0], [a, 0.0]]),
        covs=np.array([np.eye(2), np.eye(2)]),
        weights=np.array([0.5, 0.5]),
    )


def _warmup(gmm, seed):
    res = run_bam(
        gmm.score,
        np.zeros(D),
        np.eye(D),
        T_BAM_WARMUP,
        BAM_BATCH,
        BAM_LAMBDA,
        np.random.default_rng(seed),
    )
    L = np.linalg.cholesky(res.Sigma + 1e-10 * np.eye(D))
    X0 = res.mu + np.random.default_rng(seed + 20_000).standard_normal((N_PARTICLES, D)) @ L.T
    return res, X0


def run(method, gmm, seed, step=None, callback=None):
    eye = np.eye(D)
    if method in ("SVGD", "SVGD-AdaGrad"):
        X0 = np.random.default_rng(seed).standard_normal((N_PARTICLES, D))
        return run_preconditioned_svgd(
            gmm.score,
            X0,
            T_SVGD,
            step,
            eye,
            eye,
            adagrad=method == "SVGD-AdaGrad",
            callback=callback,
        )
    if method == "BaM":
        res = run_bam(
            gmm.score,
            np.zeros(D),
            eye,
            T_BAM_ALONE,
            BAM_BATCH,
            BAM_LAMBDA,
            np.random.default_rng(seed),
        )
        L = np.linalg.cholesky(res.Sigma + 1e-10 * eye)
        return res.mu + np.random.default_rng(seed + 10_000).standard_normal((N_PARTICLES, D)) @ L.T
    if method == "BaM-init-only-SVGD":
        _, X0 = _warmup(gmm, seed)
        return run_preconditioned_svgd(
            gmm.score, X0, T_SVGD_AFTER_WARMUP, step, eye, eye, callback=callback
        )
    if method == "BaM-SVGD":
        # Same warm-up and initial particles as the ablation above.
        return bam_svgd(
            gmm.score,
            dim=D,
            n_particles=N_PARTICLES,
            bam_iters=T_BAM_WARMUP,
            bam_batch_size=BAM_BATCH,
            bam_lambda=BAM_LAMBDA,
            svgd_iters=T_SVGD_AFTER_WARMUP,
            step_size=step,
            rng_bam=np.random.default_rng(seed),
            rng_init=np.random.default_rng(seed + 20_000),
            init_jitter=1e-10,
            callback=callback,
        ).X
    raise ValueError(method)


def sw2(method, gmm, ref, seed, step=None):
    with np.errstate(all="ignore"):
        try:
            X = run(method, gmm, seed, step)
        except np.linalg.LinAlgError:
            return np.inf, None
    if not np.all(np.isfinite(X)):
        return np.inf, None
    return sliced_w2(X, ref), X


def tune_step(method, gmm, ref):
    best, best_val = STEP_GRID[0], np.inf
    for step in STEP_GRID:
        val = np.median([sw2(method, gmm, ref, s, step)[0] for s in TUNE_SEEDS])
        if val < best_val:
            best, best_val = step, val
    return best


def evaluate(gmm, ref):
    out = {}
    for m in METHODS:
        step = tune_step(m, gmm, ref) if m in TUNED else None
        w2s, fracs, Xs, lls = [], [], [], []
        for s in EVAL_SEEDS:
            w, X = sw2(m, gmm, ref, s, step)
            w2s.append(w)
            Xs.append(X)
            if X is not None:
                fracs.append(mode_fractions(X, gmm.means))
                lls.append(float(np.mean(gmm.log_prob(X))))
        w2s = np.array(w2s)
        fracs = np.array(fracs)
        out[m] = {
            "step": step,
            "sliced_w2_per_seed": w2s,
            "sliced_w2_mean": float(np.mean(w2s)),
            "sliced_w2_std": float(np.std(w2s)),
            # total-variation distance between the particle allocation and the mixture weights
            "tv_allocation_mean": float(np.mean(0.5 * np.abs(fracs - gmm.weights).sum(axis=1))),
            "min_component_fraction_mean": float(np.mean(fracs.min(axis=1))),
            "avg_log_p_mean": float(np.mean(lls)),
            "_X": Xs,
        }
    return out


def bam_fit_summary(gmm):
    """How BaM's fitted Gaussian compares with the moment-matched one (10 seeds, 250 steps)."""
    _, S_mm = gmm.moment_matched_gaussian()
    ratios, offsets = [], []
    for s in EVAL_SEEDS:
        res = run_bam(
            gmm.score,
            np.zeros(D),
            np.eye(D),
            T_BAM_ALONE,
            BAM_BATCH,
            BAM_LAMBDA,
            np.random.default_rng(s),
        )
        ratios.append(res.Sigma[0, 0] / S_mm[0, 0])
        offsets.append(abs(res.mu[0]))
    return {
        "var_x_ratio_median": float(np.median(ratios)),
        "abs_mean_x_median": float(np.median(offsets)),
    }


def main(out_override=None):
    out = output_dir("exp2", out_override)
    tee = start_log(out)
    summary = {}
    try:
        t0 = time.time()
        # ---------------- (a) flat-topped three-component mixture ----------------
        gmm = collinear_gmm(2.0, 1.0)
        ref = gmm.sample(N_REFERENCE, np.random.default_rng(REFERENCE_SEED))
        res_a = evaluate(gmm, ref)
        fit = bam_fit_summary(gmm)
        print("(a) three components at (-2,0), (0,0), (2,0): unimodal, flat-topped density")
        print(
            f"    BaM fit: Var_x / moment-matched Var_x = {fit['var_x_ratio_median']:.2f}, "
            f"|mu_x| = {fit['abs_mean_x_median']:.2f} (medians over 10 seeds)\n"
        )
        print(
            f"{'method':<20s} {'step':>6s}   {'sliced W2 (mean ± std)':>24s}   {'TV(allocation, weights)':>24s}   {'avg log p':>10s}"
        )
        for m in METHODS:
            r = res_a[m]
            st = "-" if r["step"] is None else f"{r['step']:g}"
            print(
                f"{m:<20s} {st:>6s}   {r['sliced_w2_mean']:>14.3f} ± {r['sliced_w2_std']:.3f}   "
                f"{r['tv_allocation_mean']:>24.3f}   {r['avg_log_p_mean']:>10.3f}"
            )
        summary["flat_top_three_components"] = {
            "bam_fit": fit,
            **{m: _public(r) for m, r in res_a.items()},
        }

        # ---------------- (b) separation sweep ----------------
        print("\n(b) two components at (-a,0), (a,0); bimodal for a > 1")
        print("    sliced W2 (mean over 10 seeds) | BaM fit: Var_x / moment-matched Var_x\n")
        print(f"{'a':>5s}  " + "  ".join(f"{m:>19s}" for m in METHODS) + "   BaM Var_x ratio")
        res_b, fits = {}, {}
        for a in HALF_SEPARATIONS:
            g = two_mode(a)
            r = evaluate(g, g.sample(N_REFERENCE, np.random.default_rng(REFERENCE_SEED)))
            res_b[a], fits[a] = r, bam_fit_summary(g)
            print(
                f"{a:>5g}  "
                + "  ".join(f"{r[m]['sliced_w2_mean']:>19.3f}" for m in METHODS)
                + f"   {fits[a]['var_x_ratio_median']:>15.2f}"
            )
        summary["separation_sweep"] = {
            f"a={a:g}": {"bam_fit": fits[a], **{m: _public(r) for m, r in res_b[a].items()}}
            for a in HALF_SEPARATIONS
        }
        print(f"\nelapsed {time.time() - t0:.0f}s")
        save_json(summary, out / "metrics.json")

        figure_flat_top(res_a, gmm, out)
        figure_sweep(res_b, fits, out)
        figure_failure(res_b, out)
        print(f"\nFigures and metrics written to {display_path(out)}")
    finally:
        stop_log(tee)


def _public(r):
    return {k: v for k, v in r.items() if not k.startswith("_")}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _density(gmm, xlim, ylim):
    XX, YY = np.meshgrid(np.linspace(*xlim, 160), np.linspace(*ylim, 90))
    return XX, YY, np.exp(gmm.log_prob(np.stack([XX.ravel(), YY.ravel()], 1))).reshape(XX.shape)


def _panel(ax, X, gmm, grid, color, xlim, ylim):
    ax.contourf(*grid, levels=10, cmap="Blues", alpha=0.6)
    ax.scatter(X[:, 0], X[:, 1], s=12, c=color, alpha=0.8, edgecolors="k", linewidths=0.3)
    ax.scatter(gmm.means[:, 0], gmm.means[:, 1], marker="x", c="red", s=80, linewidths=2)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")


def figure_flat_top(res, gmm, out, seed=0):
    xlim, ylim = (-5, 5), (-3, 3)
    grid = _density(gmm, xlim, ylim)
    fig, axes = plt.subplots(1, len(METHODS), figsize=(18, 3.6))
    for ax, m in zip(axes, METHODS):
        _panel(ax, res[m]["_X"][seed], gmm, grid, COLORS[m], xlim, ylim)
        ax.set_title(f"{m}\nsliced W2 = {res[m]['sliced_w2_mean']:.3f} (10-seed mean)", fontsize=9)
    fig.suptitle(
        f"Figure 2a: flat-topped three-component mixture, seed {seed} (red x = component means)",
        y=1.04,
    )
    fig.tight_layout()
    savefig(fig, out / "fig2a_flat_top_particles.png")


def figure_sweep(res, fits, out):
    a = np.array(HALF_SEPARATIONS)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    for m in METHODS:
        mean = np.array([res[x][m]["sliced_w2_mean"] for x in a])
        sd = np.array([res[x][m]["sliced_w2_std"] for x in a])
        ax.errorbar(a, mean, yerr=sd, marker="o", capsize=3, lw=2, color=COLORS[m], label=m)
    ax.axvline(1.0, color="gray", ls=":", alpha=0.7)
    ax.text(1.03, ax.get_ylim()[1] * 0.92, "bimodal for a > 1", fontsize=8, color="gray")
    ax.set_xlabel("half-separation a (modes at ±a, unit variance)")
    ax.set_ylabel("sliced W2 to the target (mean ± std, 10 seeds)")
    ax.set_title("Accuracy across mode separations")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.plot(a, [fits[x]["var_x_ratio_median"] for x in a], "o-", color=COLORS["BaM"], lw=2)
    ax.axhline(1.0, color="k", ls=":", lw=1)
    ax.plot(a, 1.0 / (1.0 + a**2), "k--", lw=1, label="single-component fit: 1 / (1 + a²)")
    ax.set_xlabel("half-separation a")
    ax.set_ylabel("BaM Var_x / moment-matched Var_x (median)")
    ax.set_title("What the BaM warm-up converges to")
    ax.legend(fontsize=8)
    fig.suptitle(
        "Figure 2b: where BaM-SVGD stops working: once BaM locks onto one mode, so does BaM-SVGD",
        y=1.02,
    )
    fig.tight_layout()
    savefig(fig, out / "fig2b_separation_sweep.png")


def figure_failure(res, out, a_vals=(1.0, 4.0), seed=0):
    fig, axes = plt.subplots(len(a_vals), len(METHODS), figsize=(18, 3.4 * len(a_vals)))
    for i, a in enumerate(a_vals):
        g = two_mode(a)
        xlim, ylim = (-a - 4, a + 4), (-3.5, 3.5)
        grid = _density(g, xlim, ylim)
        for j, m in enumerate(METHODS):
            _panel(axes[i, j], res[a][m]["_X"][seed], g, grid, COLORS[m], xlim, ylim)
            if i == 0:
                axes[i, j].set_title(m, fontsize=9)
        axes[i, 0].set_ylabel(f"a = {a:g}", fontsize=10)
    fig.suptitle(
        f"Figure 2c: particles at a = {a_vals[0]:g} (BaM fits a wide Gaussian) "
        f"and a = {a_vals[1]:g} (BaM locks onto one mode), seed {seed}",
        y=1.02,
    )
    fig.tight_layout()
    savefig(fig, out / "fig2c_failure_case.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--out", default=None, help="output directory (default: results/exp2)")
    main(p.parse_args().out)
