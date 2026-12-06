"""Experiment 2: Gaussian-mixture targets.

(a) Flat-topped mixture. Equal-weight mixture of N((-2,0), I), N((0,0), I),
    N((2,0), I). Its density has a single mode (at the origin) and a flat top,
    so it is strongly non-Gaussian but not multimodal.

(b) Separation sweep. Equal-weight mixture of N((-a,0), I) and N((a,0), I) for
    a in {0.5, 1, 1.5, 2, 2.5, 3, 4}; the density is bimodal for a > 1. This
    locates where the BaM warm-up stops fitting a single wide Gaussian and
    collapses onto one mode, and what that does to BaM-SVGD.

Starting points. Both targets are symmetric about the origin, so a method
started at N(0, I) begins exactly at the centre of symmetry, which favours
particle methods on symmetric bimodal targets. Every method is therefore run
from three starting points m0 in {(0,0), (2,1), (-3,2)}: SVGD particles start
from N(m0, I) and BaM (also inside BaM-SVGD) from the Gaussian N(m0, I).

Budget: 5,000 score evaluations, n = 100 particles.

Methods: SVGD and SVGD-AdaGrad; BaM (250 steps, then 100 iid samples);
BaM-init-only-SVGD (ablation: BaM-SVGD's warm-up and initial particles, then
vanilla SVGD); BaM-SVGD. All SVGD variants share one implementation and kernel
convention. The step size (0.01 to 300) and the bandwidth multiplier (1/32 to
8) are tuned jointly for each target and starting point, with 10 tuning seeds
disjoint from the 10 evaluation seeds, minimising the median sliced
Wasserstein-2 distance to 5,000 reference samples; the median (with its
interquartile range) is also what is reported, and diverged runs are counted
separately.

Usage:
    python -m experiments.exp2_mixtures [--out DIR]
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from bamsvgd import bam_svgd, run_bam, run_preconditioned_svgd
from bamsvgd.metrics import mode_fractions, sliced_w2
from bamsvgd.targets import GaussianMixture, collinear_gmm
from experiments._common import (
    METHOD_STYLE,
    PAGE_WIDTH,
    REFERENCE_COLOR,
    SIZE_NOTE,
    display_path,
    line_style,
    load_json,
    output_dir,
    panel_letters,
    plt,
    save_json,
    savefig,
    start_log,
    stop_log,
    suptitle_above,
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
# Wide grids: on well-separated modes the best settings are aggressive (large steps,
# narrow kernels), so narrower grids would understate what every method can do.
STEP_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
BANDWIDTH_GRID = [1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0, 2.0, 4.0, 8.0]
N_REFERENCE = 5000
REFERENCE_SEED = 999
HALF_SEPARATIONS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
STARTS = {"(0,0)": (0.0, 0.0), "(2,1)": (2.0, 1.0), "(-3,2)": (-3.0, 2.0)}
CENTRE = "(0,0)"
OFF_CENTRE = [k for k in STARTS if k != CENTRE]
BALANCED = 0.3  # a run "covers both modes" if each mode holds at least this fraction of particles

METHODS = ["SVGD", "SVGD-AdaGrad", "BaM", "BaM-init-only-SVGD", "BaM-SVGD"]
TUNED = [m for m in METHODS if m != "BaM"]


def two_mode(a: float) -> GaussianMixture:
    return GaussianMixture(
        means=np.array([[-a, 0.0], [a, 0.0]]),
        covs=np.array([np.eye(2), np.eye(2)]),
        weights=np.array([0.5, 0.5]),
    )


def _bam(gmm, seed, m0, n_iter):
    return run_bam(
        gmm.score, m0, np.eye(D), n_iter, BAM_BATCH, BAM_LAMBDA, np.random.default_rng(seed)
    )


def run(method, gmm, seed, m0, hp=None, callback=None):
    """Run one method from starting point ``m0`` with ``hp = (step, bandwidth_mult)``."""
    eye = np.eye(D)
    m0 = np.asarray(m0, dtype=float)
    step, bw = hp if hp is not None else (None, 1.0)
    if method in ("SVGD", "SVGD-AdaGrad"):
        X0 = m0 + np.random.default_rng(seed).standard_normal((N_PARTICLES, D))
        return run_preconditioned_svgd(
            gmm.score,
            X0,
            T_SVGD,
            step,
            eye,
            eye,
            bandwidth_mult=bw,
            adagrad=method == "SVGD-AdaGrad",
            callback=callback,
        )
    if method == "BaM":
        res = _bam(gmm, seed, m0, T_BAM_ALONE)
        L = np.linalg.cholesky(res.Sigma + 1e-10 * eye)
        return res.mu + np.random.default_rng(seed + 10_000).standard_normal((N_PARTICLES, D)) @ L.T
    if method == "BaM-init-only-SVGD":
        # Same warm-up and initial particles as BaM-SVGD below, then vanilla SVGD.
        res = _bam(gmm, seed, m0, T_BAM_WARMUP)
        L = np.linalg.cholesky(res.Sigma + 1e-10 * eye)
        X0 = res.mu + np.random.default_rng(seed + 20_000).standard_normal((N_PARTICLES, D)) @ L.T
        return run_preconditioned_svgd(
            gmm.score,
            X0,
            T_SVGD_AFTER_WARMUP,
            step,
            eye,
            eye,
            bandwidth_mult=bw,
            callback=callback,
        )
    if method == "BaM-SVGD":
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
            bandwidth_mult=bw,
            bam_mu0=m0,
            callback=callback,
        ).X
    raise ValueError(method)


def sw2(method, gmm, ref, seed, m0, hp=None):
    """(sliced W2, particles); a run that fails or leaves non-finite particles gives (inf, None)."""
    with np.errstate(all="ignore"):
        try:
            X = run(method, gmm, seed, m0, hp)
        except np.linalg.LinAlgError:
            return np.inf, None
    if not np.all(np.isfinite(X)):
        return np.inf, None
    return sliced_w2(X, ref), X


def tune(method, gmm, ref, m0):
    best, best_val = (STEP_GRID[0], 1.0), np.inf
    for step in STEP_GRID:
        for bw in BANDWIDTH_GRID:
            val = np.median([sw2(method, gmm, ref, s, m0, (step, bw))[0] for s in TUNE_SEEDS])
            if val < best_val:
                best, best_val = (step, bw), val
    return best


def _iqr(a):
    a = np.asarray(a, float)
    return float(np.subtract(*np.percentile(a, [75, 25]))) if np.all(np.isfinite(a)) else np.nan


def evaluate(gmm, ref, m0):
    out = {}
    for m in METHODS:
        hp = tune(m, gmm, ref, m0) if m in TUNED else None
        w2s, fracs, Xs = [], [], []
        for s in EVAL_SEEDS:
            w, X = sw2(m, gmm, ref, s, m0, hp)
            w2s.append(w)
            Xs.append(X)
            fracs.append(
                mode_fractions(X, gmm.means) if X is not None else np.full(len(gmm.weights), np.nan)
            )
        w2s, fracs = np.array(w2s), np.array(fracs)
        out[m] = {
            "step": None if hp is None else hp[0],
            "bandwidth_mult": None if hp is None else hp[1],
            "sliced_w2_per_seed": w2s,
            "sliced_w2_median": float(np.median(w2s)),
            "sliced_w2_iqr": _iqr(w2s),
            "diverged": int((~np.isfinite(w2s)).sum()),
            "min_component_fraction_per_seed": fracs.min(axis=1),
            "_X": Xs,
        }
    return out


def bam_fit_summary(gmm):
    """How BaM's fitted Gaussian compares with the moment-matched one (10 seeds, 250 steps)."""
    _, S_mm = gmm.moment_matched_gaussian()
    ratios, offsets = [], []
    for s in EVAL_SEEDS:
        res = _bam(gmm, s, np.zeros(D), T_BAM_ALONE)
        ratios.append(res.Sigma[0, 0] / S_mm[0, 0])
        offsets.append(abs(res.mu[0]))
    return {
        "var_x_ratio_median": float(np.median(ratios)),
        "abs_mean_x_median": float(np.median(offsets)),
    }


def _cell(r):
    s = f"{r['sliced_w2_median']:.3f}"
    if np.isfinite(r["sliced_w2_iqr"]):
        s += f" ({r['sliced_w2_iqr']:.3f})"
    return s + (f" [{r['diverged']} div]" if r["diverged"] else "")


def _hp(r):
    return "-" if r["step"] is None else f"{r['step']:g},x{r['bandwidth_mult']:g}"


def _target(key):
    return collinear_gmm(2.0, 1.0) if key == "flat" else two_mode(key)


def _job(args):
    """Tune and evaluate every method on one (target, starting point) pair."""
    key, start = args
    gmm = _target(key)
    ref = gmm.sample(N_REFERENCE, np.random.default_rng(REFERENCE_SEED))
    return args, evaluate(gmm, ref, STARTS[start])


def run_all(n_workers=None):
    jobs = [(k, st) for k in ["flat", *HALF_SEPARATIONS] for st in STARTS]
    n_workers = n_workers or os.cpu_count() or 1
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        done = dict(ex.map(_job, jobs))
    return done


def pooled(results, starts, m, key):
    return np.concatenate([np.asarray(results[k][m][key], float) for k in starts])


def main(out_override=None):
    out = output_dir("exp2", out_override)
    tee = start_log(out)
    summary = {}
    try:
        t0 = time.time()
        # ---------------- (a) flat-topped three-component mixture ----------------
        done = run_all()
        gmm = _target("flat")
        res_a = {k: done[("flat", k)] for k in STARTS}
        fit = bam_fit_summary(gmm)
        print("(a) three components at (-2,0), (0,0), (2,0): unimodal, flat-topped density")
        print(
            f"    BaM fit: Var_x / moment-matched Var_x = {fit['var_x_ratio_median']:.2f}, "
            f"|mu_x| = {fit['abs_mean_x_median']:.2f} (medians over 10 seeds)"
        )
        print(
            "    sliced W2, median (IQR) over 10 seeds; tuned step and bandwidth multiplier in brackets\n"
        )
        print(f"{'method':<20s}" + "".join(f"{'start ' + k:>34s}" for k in STARTS))
        for m in METHODS:
            print(
                f"{m:<20s}"
                + "".join(
                    f"{_cell(res_a[k][m]) + ' [' + _hp(res_a[k][m]) + ']':>34s}" for k in STARTS
                )
            )
        diffs = pooled(res_a, STARTS, "BaM-SVGD", "sliced_w2_per_seed") - pooled(
            res_a, STARTS, "SVGD", "sliced_w2_per_seed"
        )
        paired = {
            "mean_difference": float(np.mean(diffs)),
            "standard_error": float(np.std(diffs, ddof=1) / np.sqrt(len(diffs))),
            "bam_svgd_better_fraction": float(np.mean(diffs < 0)),
        }
        print(
            f"\n    BaM-SVGD minus SVGD, paired over all {len(diffs)} (start, seed) runs: "
            f"{paired['mean_difference']:+.3f} ± {paired['standard_error']:.3f} (s.e.); "
            f"BaM-SVGD better in {np.sum(diffs < 0)}/{len(diffs)}"
        )
        summary["flat_top_three_components"] = {
            "bam_fit": fit,
            "bam_svgd_minus_svgd": paired,
            **{k: {m: _public(r) for m, r in res_a[k].items()} for k in STARTS},
        }

        # ---------------- (b) separation sweep ----------------
        print("\n(b) two components at (-a,0), (a,0); bimodal for a > 1")
        print(
            "    median sliced W2 | runs with at least "
            f"{BALANCED:.0%} of the particles in each mode\n"
        )
        res_b, fits = {}, {}
        for a in HALF_SEPARATIONS:
            res_b[a] = {k: done[(a, k)] for k in STARTS}
            fits[a] = bam_fit_summary(two_mode(a))
        for label, starts in [
            ("start at the centre of symmetry (0,0)", [CENTRE]),
            ("off-centre starts (2,1) and (-3,2), pooled", OFF_CENTRE),
        ]:
            n_runs = len(starts) * len(EVAL_SEEDS)
            print(f"  {label}")
            print(f"{'a':>5s}  " + "  ".join(f"{m:>19s}" for m in METHODS) + "   BaM Var_x ratio")
            for a in HALF_SEPARATIONS:
                cells = []
                for m in METHODS:
                    w = pooled(res_b[a], starts, m, "sliced_w2_per_seed")
                    f = pooled(res_b[a], starts, m, "min_component_fraction_per_seed")
                    cells.append(f"{np.median(w):.3f} | {int(np.sum(f >= BALANCED))}/{n_runs}")
                print(
                    f"{a:>5g}  "
                    + "  ".join(f"{c:>19s}" for c in cells)
                    + f"   {fits[a]['var_x_ratio_median']:>15.2f}"
                )
            print()
        summary["separation_sweep"] = {
            f"a={a:g}": {
                "bam_fit": fits[a],
                **{k: {m: _public(r) for m, r in res_b[a][k].items()} for k in STARTS},
            }
            for a in HALF_SEPARATIONS
        }
        print(f"elapsed {time.time() - t0:.0f}s")
        save_json(summary, out / "metrics.json")

        figure_flat_top(res_a[CENTRE], gmm, out)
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


def _panel(ax, X, gmm, grid, method, xlim, ylim):
    """Target density (grey contours), particles, component means (black plus signs)."""
    ax.contourf(*grid, levels=8, cmap="Greys", alpha=0.45)
    if X is not None:
        ax.scatter(
            X[:, 0], X[:, 1], s=4, color=METHOD_STYLE[method]["color"], alpha=0.9, linewidths=0
        )
    ax.scatter(gmm.means[:, 0], gmm.means[:, 1], marker="+", color="black", s=30, linewidths=1)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#BBBBBB")


def _limits(Xs, half_x, half_y):
    """Symmetric limits that hold the default box and every particle, with a margin."""
    pts = [X for X in Xs if X is not None]
    if pts:
        P = np.concatenate(pts)
        half_x = max(half_x, float(np.abs(P[:, 0]).max()) + 0.5)
        half_y = max(half_y, float(np.abs(P[:, 1]).max()) + 0.5)
    return (-half_x, half_x), (-half_y, half_y)


def figure_flat_top(res, gmm, out, seed=0):
    xlim, ylim = _limits([res[m]["_X"][seed] for m in METHODS], 5.0, 3.0)
    grid = _density(gmm, xlim, ylim)
    fig, axes = plt.subplots(1, len(METHODS), figsize=(PAGE_WIDTH, 1.55))
    for ax, m in zip(axes, METHODS):
        _panel(ax, res[m]["_X"][seed], gmm, grid, m, xlim, ylim)
        ax.set_title(m, fontsize=SIZE_NOTE, loc="center")
        ax.set_xlabel(f"sliced W2 {res[m]['sliced_w2_median']:.2f}", fontsize=SIZE_NOTE)
    suptitle_above(
        fig,
        "Flat-topped mixture: every SVGD variant recovers the target; "
        "BaM's single Gaussian does not",
        x=0.0,
        ha="left",
    )
    savefig(fig, out / "fig2a_flat_top_particles.png")


def figure_sweep(res, fits, out):
    a = np.array(HALF_SEPARATIONS)
    fig = plt.figure(figsize=(PAGE_WIDTH, 2.9))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 0.3, 1], wspace=0.08)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1], sharey=ax_a)
    ax_c = fig.add_subplot(gs[0, 3])
    for ax, starts, title in [
        (ax_a, [CENTRE], "Centre start:\nSVGD stays accurate"),
        (ax_b, OFF_CENTRE, "Off-centre starts:\nAdaGrad degrades least"),
    ]:
        for m in METHODS:
            ws = [pooled(res[x], starts, m, "sliced_w2_per_seed") for x in a]
            med = np.array([np.median(w) for w in ws])
            lo = np.array([np.percentile(w, 25) for w in ws])
            hi = np.array([np.percentile(w, 75) for w in ws])
            ok = np.isfinite(med) & np.isfinite(lo) & np.isfinite(hi)
            ax.errorbar(a[ok], med[ok], yerr=[med[ok] - lo[ok], hi[ok] - med[ok]], **line_style(m))
        ax.axvline(1.0, color=REFERENCE_COLOR, ls=":", lw=0.8, zorder=0)
        ax.set_xlabel("half-separation a")
        ax.set_title(title)
    ax_a.annotate(
        "bimodal\nfor a > 1",
        (1.0, 1),
        xycoords=("data", "axes fraction"),
        textcoords="offset points",
        xytext=(3, -2),
        ha="left",
        va="top",
        fontsize=SIZE_NOTE,
        color=REFERENCE_COLOR,
    )
    ax_a.set_ylabel("sliced W2 to the target\n(median and IQR)")
    ax_a.set_ylim(bottom=0)
    plt.setp(ax_b.get_yticklabels(), visible=False)
    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=len(METHODS),
        handlelength=1.6,
        columnspacing=1.2,
    )
    ratio = [fits[x]["var_x_ratio_median"] for x in a]
    ax_c.plot(a, ratio, **{**line_style("BaM"), "label": None})
    ax_c.plot(a, 1.0 / (1.0 + a**2), ls="--", color=REFERENCE_COLOR, lw=1, label="one component")
    ax_c.axhline(1.0, color=REFERENCE_COLOR, ls=":", lw=0.8)
    ax_c.annotate(
        "target",
        (a[-1], 1.0),
        textcoords="offset points",
        xytext=(0, 3),
        ha="right",
        fontsize=SIZE_NOTE,
        color=REFERENCE_COLOR,
    )
    ax_c.legend(loc="upper right", bbox_to_anchor=(1.0, 0.92), handlelength=1.8)
    ax_c.set_xlabel("half-separation a")
    ax_c.set_ylabel("BaM variance along the\nmode axis, relative to target")
    ax_c.set_ylim(0, 1.12)
    ax_c.set_title("BaM's fit shrinks\nto one mode")
    fig.subplots_adjust(left=0.1, right=0.99, top=0.82, bottom=0.18)
    panel_letters(fig, (ax_a, ax_b, ax_c))
    savefig(fig, out / "fig2b_separation_sweep.png")


def figure_failure(res, out, a_vals=(2.0, 4.0), start="(2,1)", seed=0):
    fig, axes = plt.subplots(len(a_vals), len(METHODS), figsize=(PAGE_WIDTH, 2.6))
    for i, a in enumerate(a_vals):
        g = two_mode(a)
        xlim, ylim = _limits([res[a][start][m]["_X"][seed] for m in METHODS], a + 4, 3.5)
        grid = _density(g, xlim, ylim)
        for j, m in enumerate(METHODS):
            _panel(axes[i, j], res[a][start][m]["_X"][seed], g, grid, m, xlim, ylim)
            if i == 0:
                axes[i, j].set_title(m, fontsize=SIZE_NOTE, loc="center")
        axes[i, 0].set_ylabel(f"a = {a:g}")
    suptitle_above(
        fig,
        f"Off-centre start {start}, seed {seed}: at a = {a_vals[0]:g} every SVGD variant "
        f"covers both modes; at a = {a_vals[1]:g} only SVGD-AdaGrad does",
        x=0.0,
        ha="left",
    )
    savefig(fig, out / "fig2c_failure_case.png")


def _seed0(method, key, start, r):
    """Seed-0 particles of one evaluated run, re-run with its tuned hyper-parameters."""
    gmm = _target(key)
    ref = gmm.sample(N_REFERENCE, np.random.default_rng(REFERENCE_SEED))
    hp = None if r["step"] is None else (r["step"], r["bandwidth_mult"])
    return sw2(method, gmm, ref, EVAL_SEEDS[0], STARTS[start], hp)[1]


def figures_only(out_override=None):
    """Redraw the figures from an existing metrics.json (re-runs only the plotted seed-0 runs)."""
    out = output_dir("exp2", out_override)
    m = load_json(out / "metrics.json")

    def arrays(r):
        return {
            k: np.array([np.inf if x is None else x for x in v], float)
            if isinstance(v, list)
            else v
            for k, v in r.items()
        }

    flat = m["flat_top_three_components"][CENTRE]
    res_a = {
        meth: {**arrays(r), "_X": [_seed0(meth, "flat", CENTRE, r)]} for meth, r in flat.items()
    }
    res_b, fits = {}, {}
    for a in HALF_SEPARATIONS:
        blk = m["separation_sweep"][f"a={a:g}"]
        fits[a] = blk["bam_fit"]
        res_b[a] = {st: {meth: arrays(r) for meth, r in blk[st].items()} for st in STARTS}
    for a in (2.0, 4.0):
        for meth, r in res_b[a]["(2,1)"].items():
            r["_X"] = [_seed0(meth, a, "(2,1)", r)]
    figure_flat_top(res_a, _target("flat"), out)
    figure_sweep(res_b, fits, out)
    figure_failure(res_b, out)
    print(f"Figures written to {display_path(out)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--out", default=None, help="output directory (default: results/exp2)")
    p.add_argument(
        "--figures-only", action="store_true", help="redraw the figures from metrics.json"
    )
    a = p.parse_args()
    figures_only(a.out) if a.figures_only else main(a.out)
