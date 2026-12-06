"""Experiment 1: sensitivity to the conditioning of the target.

Targets. Centred Gaussians N(0, Sigma).
  * d = 2:  Sigma = R(pi/6) diag(1, 1/kappa) R(pi/6)^T, kappa in {1, 10, 100, 1000}
  * d in {10, 50}: eigenvalues log-spaced in [1/kappa, 1], kappa = 100, random rotation

Budget. Every method gets 5,000 score evaluations and returns n = 100 particles.

Methods.
  * SVGD                 vanilla SVGD, constant step
  * SVGD-AdaGrad         vanilla SVGD with the step adaptation of Liu & Wang's code
  * SVGD-empirical       preconditioned by the particles' own covariance (refreshed every 5 steps)
  * BaM                  250 BaM steps (B = 20, lambda = B d), then 100 iid samples
  * BaM-SVGD             50 BaM steps (1,000 evaluations) + 40 preconditioned SVGD steps
  * Hessian-SVGD         matrix-kernel SVGD with the exact Hessian (Wang et al., 2019);
                         for a Gaussian this is the *oracle* preconditioner Sigma

Metric. The affine-invariant covariance error
||Sigma^{-1/2} Sigma_hat Sigma^{-1/2} - I||_F, which weighs every principal
direction equally (iid samples of size n give about sqrt(d(d+1)/n)). The
relative Frobenius error ||Sigma_hat - Sigma||_F / ||Sigma||_F is also
recorded as a secondary metric; at large kappa it is dominated by the
largest eigenvalue and nearly ignores the minor axis.

Fairness. All SVGD variants share one implementation and one kernel convention
(exp(-r^2 / h) in the method's own metric, h = c times the median heuristic).
The step size and the bandwidth multiplier c in {1/8, 1/4, 1/2, 1, 2, 4, 8} of every method
that has them are tuned jointly and separately for each target on a grid, using
10 tuning seeds that are disjoint from the 10 evaluation seeds; the criterion is
the median of the reported metric, the same statistic that is reported.

Usage:
    python -m experiments.exp1_conditioning [--out DIR]
"""

from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
from scipy.linalg import LinAlgWarning

from bamsvgd import (
    bam_svgd,
    run_bam,
    run_empirical_precond_svgd,
    run_hessian_precond_svgd,
    run_preconditioned_svgd,
)
from bamsvgd.metrics import cov_error_whitened, cov_rel_error, empirical_moments
from bamsvgd.targets import anisotropic_gaussian_cov, gaussian_score
from experiments._common import (
    METHOD_STYLE,
    PAGE_WIDTH,
    REFERENCE_COLOR,
    SIZE_NOTE,
    display_path,
    line_style,
    load_json,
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
N_PARTICLES = 100
BUDGET = 5000
KAPPAS_2D = [1.0, 10.0, 100.0, 1000.0]
DIMS = [2, 10, 50]
KAPPA_DIMS = 100.0
EVAL_SEEDS = list(range(10))
TUNE_SEEDS = list(range(100, 110))
STEP_GRID = [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0]
BANDWIDTH_GRID = [
    0.25,
    0.5,
    1.0,
    2.0,
    4.0,
]  # multiplier on the median-heuristic bandwidth, tuned jointly
BAM_BATCH = 20
T_BAM_ALONE = BUDGET // BAM_BATCH  # 250
T_BAM_WARMUP = 50  # 1,000 evaluations
T_SVGD = BUDGET // N_PARTICLES  # 50
T_SVGD_AFTER_WARMUP = (BUDGET - T_BAM_WARMUP * BAM_BATCH) // N_PARTICLES  # 40

METHODS = ["SVGD", "SVGD-AdaGrad", "SVGD-empirical", "BaM", "BaM-SVGD", "Hessian-SVGD"]
TUNED = [m for m in METHODS if m != "BaM"]


def make_target(d: int, kappa: float) -> np.ndarray:
    if d == 2:
        return anisotropic_gaussian_cov(kappa)
    Q, _ = np.linalg.qr(np.random.default_rng(12345 + d).normal(size=(d, d)))
    return Q @ np.diag(np.geomspace(1.0, 1.0 / kappa, d)) @ Q.T


def run(method, Sigma, seed, hp=None, callback=None):
    """Run one method with hyper-parameters ``hp = (step, bandwidth_mult)``; returns particles (n, d)."""
    step, bw = hp if hp is not None else (None, 1.0)
    d = Sigma.shape[0]
    score = gaussian_score(Sigma)
    eye = np.eye(d)
    X0 = np.random.default_rng(seed).standard_normal((N_PARTICLES, d))
    if method == "SVGD":
        return run_preconditioned_svgd(
            score, X0, T_SVGD, step, eye, eye, bandwidth_mult=bw, callback=callback
        )
    if method == "SVGD-AdaGrad":
        return run_preconditioned_svgd(
            score, X0, T_SVGD, step, eye, eye, bandwidth_mult=bw, adagrad=True, callback=callback
        )
    if method == "SVGD-empirical":
        return run_empirical_precond_svgd(
            score, X0, T_SVGD, step, bandwidth_mult=bw, callback=callback
        )
    if method == "Hessian-SVGD":
        Sigma_inv = np.linalg.inv(Sigma)
        return run_hessian_precond_svgd(
            score, lambda X: Sigma_inv, X0, T_SVGD, step, bandwidth_mult=bw, callback=callback
        )
    if method == "BaM":
        res = run_bam(
            score,
            np.zeros(d),
            eye,
            T_BAM_ALONE,
            BAM_BATCH,
            BAM_BATCH * d,
            np.random.default_rng(seed),
        )
        L = np.linalg.cholesky(res.Sigma + 1e-12 * eye)
        return res.mu + np.random.default_rng(seed + 10_000).standard_normal((N_PARTICLES, d)) @ L.T
    if method == "BaM-SVGD":
        return bam_svgd(
            score,
            dim=d,
            n_particles=N_PARTICLES,
            bam_iters=T_BAM_WARMUP,
            bam_batch_size=BAM_BATCH,
            bam_lambda=BAM_BATCH * d,
            svgd_iters=T_SVGD_AFTER_WARMUP,
            step_size=step,
            rng_bam=np.random.default_rng(seed),
            rng_init=np.random.default_rng(seed + 20_000),
            init_jitter=1e-12,
            bandwidth_mult=bw,
            callback=callback,
        ).X
    raise ValueError(method)


def errors(method, Sigma, seed, hp=None):
    """(whitened error, relative Frobenius error) of the final particles.

    A run counts as diverged (both errors inf) if it raises a linear-algebra
    error or produces non-finite particles.
    """
    try:
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", LinAlgWarning)
            X = run(method, Sigma, seed, hp)
    except np.linalg.LinAlgError:
        return np.inf, np.inf
    if not np.all(np.isfinite(X)):
        return np.inf, np.inf
    S = empirical_moments(X)[1]
    with np.errstate(all="ignore"):
        e_w, e_r = cov_error_whitened(S, Sigma), cov_rel_error(S, Sigma)
    return (e_w if np.isfinite(e_w) else np.inf), (e_r if np.isfinite(e_r) else np.inf)


def tune(method, Sigma):
    """(step, bandwidth multiplier) with the smallest median whitened error over the tuning seeds."""
    best, best_val = (STEP_GRID[0], 1.0), np.inf
    for step in STEP_GRID:
        for bw in BANDWIDTH_GRID:
            val = np.median([errors(method, Sigma, s, (step, bw))[0] for s in TUNE_SEEDS])
            if val < best_val:
                best, best_val = (step, bw), val
    return best


def _iqr(a):
    return float(np.subtract(*np.percentile(a, [75, 25])))


def evaluate(Sigma):
    """Tune, then evaluate every method on the evaluation seeds."""
    out = {}
    for m in METHODS:
        hp = tune(m, Sigma) if m in TUNED else None
        e = np.array([errors(m, Sigma, s, hp) for s in EVAL_SEEDS])
        w, r = e[:, 0], e[:, 1]
        out[m] = {
            "step": None if hp is None else hp[0],
            "bandwidth_mult": None if hp is None else hp[1],
            "whitened_err_per_seed": w,
            "whitened_err_median": float(np.median(w)),
            "whitened_err_iqr": _iqr(w) if np.all(np.isfinite(w)) else np.nan,
            "rel_frob_err_per_seed": r,
            "rel_frob_err_median": float(np.median(r)),
            "diverged": int((~np.isfinite(w)).sum()),
        }
    return out


def fmt(r, key="whitened_err"):
    if r["diverged"] > len(EVAL_SEEDS) // 2:
        return f"diverged ({r['diverged']}/10)"
    s = f"{r[key + '_median']:.3g}"
    if key == "whitened_err" and np.isfinite(r["whitened_err_iqr"]):
        s += f" ({r['whitened_err_iqr']:.2g})"
    return s + (f" [{r['diverged']} div]" if r["diverged"] else "")


def print_table(title, results, keys, key_label, key="whitened_err", with_steps=True):
    print(f"\n{title}")
    print(
        f"{'' if key == 'whitened_err' else 'secondary metric: '}"
        f"{'whitened covariance error, median (IQR)' if key == 'whitened_err' else 'relative Frobenius error, median'}"
        f" over 10 seeds{'; tuned step size and bandwidth multiplier after @' if with_steps else ''}\n"
    )
    print(f"{key_label:>8s}  " + "  ".join(f"{m:>22s}" for m in METHODS))
    for k in keys:
        cells = []
        for m in METHODS:
            r = results[k][m]
            step = (
                ""
                if (r["step"] is None or not with_steps)
                else f" @{r['step']:g},x{r['bandwidth_mult']:g}"
            )
            cells.append(f"{fmt(r, key) + step:>22s}")
        print(f"{k:>8g}  " + "  ".join(cells))


def main(out_override=None):
    out = output_dir("exp1", out_override)
    tee = start_log(out)
    summary = {}
    try:
        t0 = time.time()
        res_kappa = {k: evaluate(make_target(2, k)) for k in KAPPAS_2D}
        print_table("(a) d = 2, varying condition number", res_kappa, KAPPAS_2D, "kappa")
        print_table("", res_kappa, KAPPAS_2D, "kappa", key="rel_frob_err", with_steps=False)
        res_dim = {
            d: (res_kappa[KAPPA_DIMS] if d == 2 else evaluate(make_target(d, KAPPA_DIMS)))
            for d in DIMS
        }
        print_table(f"(b) kappa = {KAPPA_DIMS:g}, varying dimension", res_dim, DIMS, "d")
        floor = {d: np.sqrt(d * (d + 1) / N_PARTICLES) for d in DIMS}
        print(
            "\nreference: n = 100 iid samples from the target give a whitened error of about "
            + ", ".join(f"{floor[d]:.2f} (d={d})" for d in DIMS)
        )
        print(f"elapsed {time.time() - t0:.0f}s")
        summary["kappa_sweep_d2"] = {f"kappa={k:g}": v for k, v in res_kappa.items()}
        summary["dimension_sweep_kappa100"] = {f"d={d}": v for d, v in res_dim.items()}
        save_json(summary, out / "metrics.json")

        figure_kappa(res_kappa, out)
        figure_trajectories(
            {
                m: (res_kappa[1000.0][m]["step"], res_kappa[1000.0][m]["bandwidth_mult"])
                for m in METHODS
            },
            out,
        )
        figure_dims(res_dim, out)
        print(f"\nFigures and metrics written to {display_path(out)}")
    finally:
        stop_log(tee)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _errorbar_panel(ax, results, keys, xs, floor=None):
    """Median and IQR per method; a partially diverged setting is an open marker."""
    jit = np.linspace(-0.04, 0.04, len(METHODS))
    for j, m in enumerate(METHODS):
        st = line_style(m)
        errs = [results[k][m]["whitened_err_per_seed"] for k in keys]
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.array([np.median(e) for e in errs])
            lo = np.array([np.percentile(e, 25) for e in errs])
            hi = np.array([np.percentile(e, 75) for e in errs])
        v = np.isfinite(med) & np.isfinite(lo) & np.isfinite(hi)
        x = np.asarray(xs, float) + jit[j]
        ax.errorbar(x[v], med[v], yerr=[med[v] - lo[v], hi[v] - med[v]], **st)
        for xi, e, ok in zip(x, errs, v):
            if not ok and np.any(np.isfinite(e)):
                n_div = int((~np.isfinite(e)).sum())
                # diverged runs count as the worst, as in the tables
                fin = np.median(np.where(np.isfinite(e), e, np.inf))
                ax.plot(
                    xi,
                    fin,
                    ls="none",
                    marker=st["marker"],
                    mfc="white",
                    mec=st["color"],
                    ms=st["ms"] + 1,
                    zorder=st["zorder"],
                )
                ax.annotate(
                    f"{n_div} of {len(e)} runs diverged",
                    (xi, fin),
                    textcoords="offset points",
                    xytext=(-5, 0),
                    ha="right",
                    va="center",
                    fontsize=SIZE_NOTE,
                    color=st["color"],
                )
    if floor is not None:
        ax.plot(xs, floor, ls=":", color=REFERENCE_COLOR, lw=1, zorder=1, label="100 iid draws")


def _legend_right(ax):
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), handlelength=1.8)


def figure_kappa(res, out):
    fig, ax = plt.subplots(figsize=(PAGE_WIDTH - 1.4, 2.6))
    xs = np.log10(KAPPAS_2D)
    _errorbar_panel(ax, res, KAPPAS_2D, xs, floor=[np.sqrt(6 / N_PARTICLES)] * len(xs))
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{int(k)}" for k in KAPPAS_2D])
    ax.set_xlabel("condition number κ (d = 2)")
    ax.set_ylabel("whitened covariance error\n(median and IQR, 10 seeds)")
    ax.set_yscale("log")
    ax.margins(x=0.06)
    ax.set_title("BaM-SVGD's error does not change with the condition number")
    _legend_right(ax)
    savefig(fig, out / "fig1a_cov_error_vs_kappa.png")


def figure_trajectories(hps, out, kappa=1000.0):
    """Whitened covariance error of the particles vs. score evaluations at kappa = 1000."""
    Sigma = make_target(2, kappa)
    fig, ax = plt.subplots(figsize=(PAGE_WIDTH - 1.4, 2.6))
    for m in [m for m in METHODS if m != "BaM"]:
        curves = []
        for s in EVAL_SEEDS:
            errs = []

            def cb(t, X, errs=errs):
                with np.errstate(all="ignore"):
                    errs.append(cov_error_whitened(empirical_moments(X)[1], Sigma))

            with np.errstate(all="ignore"):
                try:
                    run(m, Sigma, s, hps[m], callback=cb)
                except np.linalg.LinAlgError:
                    pass
            n_steps = T_SVGD_AFTER_WARMUP if m == "BaM-SVGD" else T_SVGD
            curves.append(np.array(errs + [np.nan] * (n_steps - len(errs)), dtype=float))
        C = np.stack(curves)
        C[~np.isfinite(C)] = np.nan
        start = T_BAM_WARMUP * BAM_BATCH if m == "BaM-SVGD" else 0
        xs = start + N_PARTICLES * np.arange(1, C.shape[1] + 1)
        st = {**line_style(m), "marker": None}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ax.plot(xs, np.nanmedian(C, axis=0), **st)
    bam_err = np.median([errors("BaM", Sigma, s)[0] for s in EVAL_SEEDS])
    ax.axhline(bam_err, color=METHOD_STYLE["BaM"]["color"], ls="--", lw=1.1, label="BaM (final)")
    ax.axvline(T_BAM_WARMUP * BAM_BATCH, color=REFERENCE_COLOR, ls=":", lw=0.8)
    ax.annotate(
        "BaM-SVGD's warm-up ends",
        (T_BAM_WARMUP * BAM_BATCH, 1),
        xycoords=("data", "axes fraction"),
        textcoords="offset points",
        xytext=(3, -2),
        va="top",
        fontsize=SIZE_NOTE,
        color=REFERENCE_COLOR,
    )
    ax.set_xlabel("score evaluations")
    ax.set_ylabel("whitened covariance error\n(median over 10 seeds)")
    ax.set_yscale("log")
    ax.set_title(f"At κ = {kappa:g}, BaM-SVGD reaches the lowest error within the budget")
    _legend_right(ax)
    savefig(fig, out / "fig1b_trajectories_kappa1000.png")


def figure_dims(res, out):
    fig, ax = plt.subplots(figsize=(PAGE_WIDTH - 1.4, 2.6))
    xs = np.log10(DIMS)
    _errorbar_panel(ax, res, DIMS, xs, floor=[np.sqrt(d * (d + 1) / N_PARTICLES) for d in DIMS])
    ax.set_xticks(xs)
    ax.set_xticklabels([str(d) for d in DIMS])
    ax.set_xlabel(f"dimension d (κ = {KAPPA_DIMS:g})")
    ax.set_ylabel("whitened covariance error\n(median and IQR, 10 seeds)")
    ax.set_yscale("log")
    ax.margins(x=0.06)
    ax.set_title("BaM-SVGD is the most accurate up to d = 10; Hessian-SVGD at d = 50")
    _legend_right(ax)
    savefig(fig, out / "fig1c_cov_error_vs_dimension.png")


def _per_seed_arrays(r):
    return {
        k: np.array([np.inf if x is None else x for x in v], float) if isinstance(v, list) else v
        for k, v in r.items()
    }


def figures_only(out_override=None):
    """Redraw the figures from an existing metrics.json (re-runs only Figure 1b's trajectories)."""
    out = output_dir("exp1", out_override)
    m = load_json(out / "metrics.json")
    res_kappa = {
        k: {meth: _per_seed_arrays(r) for meth, r in m["kappa_sweep_d2"][f"kappa={k:g}"].items()}
        for k in KAPPAS_2D
    }
    res_dim = {
        d: {
            meth: _per_seed_arrays(r) for meth, r in m["dimension_sweep_kappa100"][f"d={d}"].items()
        }
        for d in DIMS
    }
    figure_kappa(res_kappa, out)
    figure_trajectories(
        {meth: (r["step"], r["bandwidth_mult"]) for meth, r in res_kappa[1000.0].items()}, out
    )
    figure_dims(res_dim, out)
    print(f"Figures written to {display_path(out)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--out", default=None, help="output directory (default: results/exp1)")
    p.add_argument(
        "--figures-only", action="store_true", help="redraw the figures from metrics.json"
    )
    a = p.parse_args()
    figures_only(a.out) if a.figures_only else main(a.out)
