"""Experiment 3: Bayesian logistic regression on Covertype.

Posterior. p(beta | X, y) ∝ N(beta; 0, I) prod_i sigmoid(y_i beta^T x_i) over
40,000 training rows (54 features + intercept, d = 55). The 10,000 held-out rows
are split into 5,000 validation rows (used only for tuning) and 5,000 test rows.

Reference posterior. Four chains of full-batch HMC with the Laplace covariance
as inverse mass matrix (diagnostics: split R-hat and ESS are printed). Its mean
and covariance are the ground truth for the posterior-accuracy metrics. The
result is cached in results/exp3/hmc_reference.npz.

Budget. Every method gets 35,000 score evaluations on mini-batches of 200 rows
and returns 100 samples or particles:
  * SVGD, SVGD-AdaGrad   350 iterations from N(0, I)
  * Hessian-SVGD         350 iterations, mini-batch averaged-Hessian preconditioner
                         (Wang et al., 2019); the Hessian evaluations are not
                         charged to its budget
  * BaM-SVGD             300 BaM steps (B = 50) + 200 preconditioned SVGD steps
  * BaM                  700 BaM steps (B = 50), then 100 iid samples
  * ADVI                 35,000 Adam steps (mean-field Gaussian), then 100 iid samples

Tuning. Every hyper-parameter (step size, kernel bandwidth multiplier c in
{1/8, 1/4, 1/2, 1, 2, 4, 8} on the median heuristic, BaM's lambda, ADVI's learning rate) is
chosen jointly on a grid by the mean validation log-likelihood over 3 tuning seeds;
results are reported on the test set and against the HMC reference over 5
evaluation seeds. All SVGD variants share one implementation and kernel
convention.

Metrics (against the HMC reference mean m and covariance S):
  * mean error      ||S^{-1/2}(mean - m)||, in posterior standard deviations
  * sd error        average over coordinates of |log(sd_j / sd_ref_j)|, and the
                    signed average of log(sd_j / sd_ref_j) (negative = too narrow)
  * test accuracy and test log-likelihood of the posterior predictive

Wall-clock time (--timing-only): re-runs each method's 5 evaluation runs with
the hyper-parameters already tuned in metrics.json, with one BLAS thread for
every method, and writes timing.json. Times depend on the machine and
complement, not replace, the matched budget of score evaluations.

Usage:
    python scripts/download_data.py
    python -m experiments.exp3_covertype [--data PATH] [--out DIR] [--recompute-reference]
    python -m experiments.exp3_covertype --timing-only
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import time
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from bamsvgd import (
    bam_svgd,
    run_advi,
    run_bam,
    run_hessian_precond_svgd,
    run_preconditioned_svgd,
)
from bamsvgd.hmc import effective_sample_size, run_hmc, split_rhat
from bamsvgd.metrics import predictive_accuracy, predictive_log_likelihood
from bamsvgd.targets import blr_neg_hessian, blr_score
from experiments._common import (
    PAGE_WIDTH,
    REFERENCE_COLOR,
    SIZE_NOTE,
    display_path,
    environment,
    line_style,
    load_json,
    output_dir,
    panel_letters,
    plt,
    save_json,
    savefig,
    start_log,
    stop_log,
)
from experiments._covertype import DEFAULT_DATA, load_data

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
ALPHA = 1.0
N_PARTICLES = 100
SCORE_BATCH = 200
BUDGET = 35_000
BAM_BATCH = 50
T_SVGD = BUDGET // N_PARTICLES  # 350
T_BAM_WARMUP, T_SVGD_AFTER_WARMUP = 300, 200  # 15,000 + 20,000
T_BAM = BUDGET // BAM_BATCH  # 700
T_ADVI = BUDGET
JITTER = 1e-6
SPLIT_SEED = 2026
TUNE_SEEDS = [100, 101, 102]
EVAL_SEEDS = [0, 1, 2, 3, 4]
BANDWIDTH_GRID = [
    0.125,
    0.25,
    0.5,
    1.0,
    2.0,
    4.0,
    8.0,
]  # multiplier on the median-heuristic bandwidth, tuned

GRIDS = {
    "SVGD": {"step": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2], "bw": BANDWIDTH_GRID},
    "SVGD-AdaGrad": {"step": [1e-3, 3e-3, 1e-2, 3e-2, 0.1], "bw": BANDWIDTH_GRID},
    "Hessian-SVGD": {"step": [0.01, 0.03, 0.1, 0.3, 1.0], "bw": BANDWIDTH_GRID},
    "BaM-SVGD": {
        "lam": [1.0, 5.0, 50.0],
        "step": [0.01, 0.03, 0.1, 0.3, 1.0],
        "bw": BANDWIDTH_GRID,
    },
    "BaM": {"lam": [0.5, 1.0, 5.0, 50.0]},
    "ADVI": {"lr": [1e-3, 3e-3, 1e-2, 3e-2, 0.1]},
}
METHODS = list(GRIDS)
BANDWIDTH_MULTS = [0.1, 1.0, 10.0, 100.0]
WARMUP_LAMBDAS = [0.5, 1.0, 5.0, 50.0]
WARMUP_LRS = [1e-3, 1e-2, 1e-1]
WARMUP_BUDGET = 15_000

# HMC reference
HMC_CHAINS, HMC_WARMUP, HMC_SAMPLES, HMC_LEAPFROG = 4, 500, 2500, 10


# ---------------------------------------------------------------------------
# Data and reference posterior
# ---------------------------------------------------------------------------
def split_data(path):
    X_tr, y_tr, X_ho, y_ho, _ = load_data(path)
    perm = np.random.default_rng(SPLIT_SEED).permutation(len(y_ho))
    half = len(y_ho) // 2
    va, te = perm[:half], perm[half:]
    return X_tr, y_tr, X_ho[va], y_ho[va], X_ho[te], y_ho[te]


def map_and_laplace(X, y):
    """MAP (L2 logistic regression with C = 1/alpha) and the Laplace covariance."""
    clf = LogisticRegression(C=1.0 / ALPHA, fit_intercept=False, max_iter=5000, tol=1e-10).fit(X, y)
    beta = clf.coef_.ravel()
    s = expit(X @ beta)
    H = ALPHA * np.eye(X.shape[1]) + (X * (s * (1 - s))[:, None]).T @ X
    return beta, np.linalg.inv(H), clf


def hmc_reference(X, y, cache: Path, recompute=False):
    """Posterior mean and covariance from full-batch HMC (cached)."""
    key = hashlib.sha256(X.tobytes() + y.tobytes()).hexdigest()[:16]
    if cache.exists() and not recompute:
        z = np.load(cache)
        if str(z["key"]) == key:
            print(f"HMC reference loaded from {display_path(cache)}")
            return (
                z["mean"],
                z["cov"],
                {k: float(z[k]) for k in ("max_rhat", "min_ess", "accept_rate")},
            )
    beta_map, laplace_cov, _ = map_and_laplace(X, y)

    def lpg(B):
        m = (B @ X.T) * y[None, :]
        lp = -0.5 * ALPHA * np.sum(B**2, axis=1) - np.logaddexp(0, -m).sum(axis=1)
        g = -ALPHA * B + ((1.0 - expit(m)) * y[None, :]) @ X
        return lp, g

    rng = np.random.default_rng(0)
    x0 = (
        beta_map + rng.standard_normal((HMC_CHAINS, X.shape[1])) @ np.linalg.cholesky(laplace_cov).T
    )
    t0 = time.perf_counter()
    res = run_hmc(
        lpg, x0, HMC_WARMUP, HMC_SAMPLES, laplace_cov, rng, n_leapfrog=HMC_LEAPFROG, step_size=0.3
    )
    seconds = time.perf_counter() - t0
    draws = res.samples.reshape(-1, X.shape[1])
    diag = {
        "max_rhat": float(split_rhat(res.samples).max()),
        "min_ess": float(effective_sample_size(res.samples).min()),
        "accept_rate": res.accept_rate,
    }
    print(
        f"HMC reference: {HMC_CHAINS} chains x {HMC_SAMPLES} draws, step {res.step_size:.3f}, "
        f"acceptance {res.accept_rate:.2f}, max split-Rhat {diag['max_rhat']:.4f}, "
        f"min ESS {diag['min_ess']:.0f}, {seconds:.0f}s"
    )
    mean, cov = draws.mean(0), np.cov(draws.T)
    np.savez(cache, key=key, mean=mean, cov=cov, seconds=seconds, **diag)
    return mean, cov, diag


# ---------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------
class Problem:
    def __init__(self, X, y):
        self.X, self.y, self.d = X, y, X.shape[1]

    def score(self, seed, offset=100):
        return blr_score(self.X, self.y, ALPHA, SCORE_BATCH, np.random.default_rng(seed + offset))

    def run(self, method, seed, hp, bandwidth_mult=1.0):
        """``bandwidth_mult`` multiplies the tuned bandwidth multiplier ``hp["bw"]``."""
        d, eye = self.d, np.eye(self.d)
        bandwidth_mult = bandwidth_mult * hp.get("bw", 1.0)
        X0 = np.random.default_rng(seed + 1).standard_normal((N_PARTICLES, d))
        if method in ("SVGD", "SVGD-AdaGrad"):
            return run_preconditioned_svgd(
                self.score(seed),
                X0,
                T_SVGD,
                hp["step"],
                eye,
                eye,
                bandwidth_mult=bandwidth_mult,
                adagrad=method == "SVGD-AdaGrad",
            )
        if method == "Hessian-SVGD":
            hess = blr_neg_hessian(
                self.X, self.y, ALPHA, SCORE_BATCH, np.random.default_rng(seed + 200)
            )
            return run_hessian_precond_svgd(
                self.score(seed), hess, X0, T_SVGD, hp["step"], bandwidth_mult=bandwidth_mult
            )
        if method == "BaM-SVGD":
            return bam_svgd(
                self.score(seed),
                svgd_score_fn=self.score(seed, offset=300),
                dim=d,
                n_particles=N_PARTICLES,
                bam_iters=T_BAM_WARMUP,
                bam_batch_size=BAM_BATCH,
                bam_lambda=hp["lam"],
                svgd_iters=T_SVGD_AFTER_WARMUP,
                step_size=hp["step"],
                rng_bam=np.random.default_rng(seed),
                rng_init=np.random.default_rng(seed + 2),
                bam_chol_jitter=1e-8,
                init_jitter=JITTER,
                metric_jitter=JITTER,
                bandwidth_mult=bandwidth_mult,
            ).X
        if method == "BaM":
            return self.bam_samples(seed, hp["lam"], T_BAM)
        if method == "ADVI":
            return self.advi_samples(seed, hp["lr"], T_ADVI)
        raise ValueError(method)

    def bam_samples(self, seed, lam, n_iter):
        res = run_bam(
            self.score(seed),
            np.zeros(self.d),
            np.eye(self.d),
            n_iter,
            BAM_BATCH,
            lam,
            np.random.default_rng(seed),
            chol_jitter=1e-8,
        )
        L = np.linalg.cholesky(res.Sigma + JITTER * np.eye(self.d))
        return (
            res.mu + np.random.default_rng(seed + 10).standard_normal((N_PARTICLES, self.d)) @ L.T
        )

    def advi_samples(self, seed, lr, n_iter):
        res = run_advi(self.score(seed), self.d, n_iter, lr, np.random.default_rng(seed))
        return (
            res.mu
            + np.random.default_rng(seed + 10).standard_normal((N_PARTICLES, self.d)) * res.sigma
        )


def safe_run(prob, method, seed, hp, **kw):
    try:
        with np.errstate(all="ignore"):
            S = prob.run(method, seed, hp, **kw)
    except np.linalg.LinAlgError:
        return None
    return S if np.all(np.isfinite(S)) else None


class Evaluator:
    def __init__(self, X_va, y_va, X_te, y_te, ref_mean, ref_cov):
        self.va, self.te = (X_va, y_va), (X_te, y_te)
        self.m, self.sd = ref_mean, np.sqrt(np.diag(ref_cov))
        w, V = np.linalg.eigh(ref_cov)
        self.W = V @ np.diag(w**-0.5) @ V.T

    def val_ll(self, S):
        return -np.inf if S is None else predictive_log_likelihood(*self.va, S)

    def metrics(self, S):
        if S is None:
            return {
                k: np.nan
                for k in ("test_acc", "test_ll", "mean_err_sd", "sd_log_err", "sd_log_bias")
            }
        sd = S.std(axis=0, ddof=1)
        return {
            "test_acc": predictive_accuracy(*self.te, S),
            "test_ll": predictive_log_likelihood(*self.te, S),
            "mean_err_sd": float(np.linalg.norm(self.W @ (S.mean(0) - self.m))),
            "sd_log_err": float(np.mean(np.abs(np.log(sd / self.sd)))),
            "sd_log_bias": float(np.mean(np.log(sd / self.sd))),
        }


def tune(prob, ev, method):
    grid = GRIDS[method]
    names = list(grid)
    best, best_val = None, -np.inf
    for values in itertools.product(*(grid[n] for n in names)):
        hp = dict(zip(names, values))
        val = np.mean([ev.val_ll(safe_run(prob, method, s, hp)) for s in TUNE_SEEDS])
        if val > best_val:
            best, best_val = hp, val
    return best, best_val


def main(data_path=None, out_override=None, recompute_reference=False):
    out = output_dir("exp3", out_override)
    tee = start_log(out)
    summary = {}
    try:
        t0 = time.time()
        X_tr, y_tr, X_va, y_va, X_te, y_te = split_data(
            Path(data_path) if data_path else DEFAULT_DATA
        )
        print(f"train {len(y_tr)}, validation {len(y_va)}, test {len(y_te)}, d = {X_tr.shape[1]}")
        beta_map, _, clf = map_and_laplace(X_tr, y_tr)
        print(f"MAP test accuracy {clf.score(X_te, y_te):.4f}")
        ref_mean, ref_cov, diag = hmc_reference(
            X_tr, y_tr, out / "hmc_reference.npz", recompute_reference
        )
        summary["map_test_accuracy"] = float(clf.score(X_te, y_te))
        summary["hmc_diagnostics"] = diag
        ev = Evaluator(X_va, y_va, X_te, y_te, ref_mean, ref_cov)
        # Reference values for 100 iid draws from the exact posterior moments (Gaussian approximation).
        L = np.linalg.cholesky(ref_cov)
        iid = [
            ev.metrics(
                ref_mean
                + np.random.default_rng(s).standard_normal((N_PARTICLES, X_tr.shape[1])) @ L.T
            )
            for s in range(20)
        ]
        floor = {k: float(np.mean([r[k] for r in iid])) for k in iid[0]}
        summary["iid_reference_100_draws"] = floor
        prob = Problem(X_tr, y_tr)

        # ---------------- (a) main comparison ----------------
        print(
            f"\n(a) matched budget of {BUDGET:,} score evaluations; mean ± std over {len(EVAL_SEEDS)} seeds\n"
        )
        hdr = f"{'method':<14s} {'tuned':<26s} {'mean err (sd)':>15s} {'|log sd ratio|':>16s} {'log sd ratio':>14s} {'test acc':>16s} {'test log-lik':>16s}"
        print(hdr)
        main_res, tuned = {}, {}
        for m in METHODS:
            hp, _ = tune(prob, ev, m)
            tuned[m] = hp
            rows = [ev.metrics(safe_run(prob, m, s, hp)) for s in EVAL_SEEDS]
            agg = {
                k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows])))
                for k in rows[0]
            }
            main_res[m] = {"hyperparameters": hp, "per_seed": rows, "mean_std": agg}
            hps = ", ".join(f"{k}={v:g}" for k, v in hp.items())
            print(
                f"{m:<14s} {hps:<26s} {agg['mean_err_sd'][0]:>8.3f} ± {agg['mean_err_sd'][1]:.3f}"
                f" {agg['sd_log_err'][0]:>9.3f} ± {agg['sd_log_err'][1]:.3f}"
                f" {agg['sd_log_bias'][0]:>+13.3f}"
                f" {agg['test_acc'][0]:>9.4f} ± {agg['test_acc'][1]:.4f}"
                f" {agg['test_ll'][0]:>9.4f} ± {agg['test_ll'][1]:.4f}"
            )
        print(
            f"{'100 iid draws':<14s} {'(exact moments)':<26s} {floor['mean_err_sd']:>8.3f}        "
            f" {floor['sd_log_err']:>9.3f}         {floor['sd_log_bias']:>+13.3f} {floor['test_acc']:>9.4f}         {floor['test_ll']:>9.4f}"
        )
        summary["main"] = main_res

        # ---------------- (b) bandwidth sensitivity ----------------
        kernel_methods = ["SVGD", "SVGD-AdaGrad", "Hessian-SVGD", "BaM-SVGD"]
        print(
            f"\n(b) kernel bandwidth x {BANDWIDTH_MULTS} relative to each tuned bandwidth; mean over {len(EVAL_SEEDS)} seeds"
        )
        print(f"{'method':<14s}" + "".join(f"{'x' + format(c, 'g'):>26s}" for c in BANDWIDTH_MULTS))
        print(f"{'':<14s}" + "".join(f"{'acc / mean err (sd)':>26s}" for _ in BANDWIDTH_MULTS))
        bw = {}
        for m in kernel_methods:
            bw[m] = {}
            cells = []
            for c in BANDWIDTH_MULTS:
                rows = [
                    ev.metrics(safe_run(prob, m, s, tuned[m], bandwidth_mult=c)) for s in EVAL_SEEDS
                ]
                acc = float(np.mean([r["test_acc"] for r in rows]))
                me = float(np.mean([r["mean_err_sd"] for r in rows]))
                bw[m][c] = {
                    "test_acc": acc,
                    "mean_err_sd": me,
                    "test_acc_std": float(np.std([r["test_acc"] for r in rows])),
                }
                cells.append(f"{acc:.4f} / {me:.2f}")
            print(f"{m:<14s}" + "".join(f"{c:>26s}" for c in cells))
        summary["bandwidth"] = bw

        # ---------------- (c) warm-up robustness ----------------
        print(
            f"\n(c) Gaussian warm-ups at {WARMUP_BUDGET:,} score evaluations, every setting reported (no selection)"
        )
        warm = {"BaM": {}, "ADVI": {}}
        for lam in WARMUP_LAMBDAS:
            rows = [
                ev.metrics(prob.bam_samples(s, lam, WARMUP_BUDGET // BAM_BATCH)) for s in EVAL_SEEDS
            ]
            warm["BaM"][f"lambda={lam:g}"] = _agg(rows)
            print(f"BaM  lambda={lam:<6g}  " + _fmt(warm["BaM"][f"lambda={lam:g}"]))
        for lr in WARMUP_LRS:
            rows = [ev.metrics(prob.advi_samples(s, lr, WARMUP_BUDGET)) for s in EVAL_SEEDS]
            warm["ADVI"][f"lr={lr:g}"] = _agg(rows)
            print(f"ADVI lr={lr:<10g}  " + _fmt(warm["ADVI"][f"lr={lr:g}"]))
        summary["warmup"] = warm
        print(f"\nelapsed {time.time() - t0:.0f}s")
        save_json(summary, out / "metrics.json")

        figure_main(main_res, floor, out)
        figure_bandwidth(bw, out)
        print(f"\nFigures and metrics written to {display_path(out)}")
    finally:
        stop_log(tee)


def _agg(rows):
    return {
        k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows])))
        for k in rows[0]
    }


def _fmt(a):
    return (
        f"test acc {a['test_acc'][0]:.4f} ± {a['test_acc'][1]:.4f}, test log-lik {a['test_ll'][0]:.4f}, "
        f"mean err {a['mean_err_sd'][0]:.2f} sd, |log sd ratio| {a['sd_log_err'][0]:.3f}"
    )


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def figure_main(res, floor, out):
    """Points with mean ± sd over seeds (bars would misread on a log axis)."""
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH, 2.7))
    x = np.arange(len(METHODS))
    panels = [
        (
            axes[0],
            "mean_err_sd",
            "posterior-mean error\n(posterior standard deviations)",
            "BaM-SVGD and ADVI are closest\nto the posterior mean",
        ),
        (
            axes[1],
            "sd_log_err",
            "marginal standard-deviation\nerror (0 = exact)",
            "BaM-SVGD and BaM get the\nmarginal spreads right",
        ),
    ]
    for ax, key, ylabel, title in panels:
        for xi, m in zip(x, METHODS):
            mean, sd = res[m]["mean_std"][key]
            st = line_style(m)
            ax.errorbar(
                xi,
                mean,
                yerr=sd,
                ls="none",
                marker=st["marker"],
                color=st["color"],
                ms=st["ms"] + 1,
                zorder=st["zorder"],
                elinewidth=1,
            )
        ax.axhline(floor[key], color=REFERENCE_COLOR, ls=":", lw=1, zorder=0)
        ax.annotate(
            "100 iid draws from the HMC moments",
            (x[0] - 0.3, floor[key]),
            textcoords="offset points",
            xytext=(0, 3),
            fontsize=SIZE_NOTE,
            color=REFERENCE_COLOR,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(METHODS, rotation=30, ha="right")
        ax.set_xlim(-0.6, len(METHODS) - 0.4)
        ax.set_yscale("log")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    fig.tight_layout(w_pad=2.0)
    panel_letters(fig, axes)
    savefig(fig, out / "fig3a_posterior_accuracy.png")


def figure_bandwidth(bw, out):
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH, 2.7))
    xs = np.log10(BANDWIDTH_MULTS)
    for m, r in bw.items():
        st = line_style(m)
        axes[0].plot(xs, [r[c]["test_acc"] for c in BANDWIDTH_MULTS], **st)
        axes[1].plot(xs, [r[c]["mean_err_sd"] for c in BANDWIDTH_MULTS], **st)
    for ax in axes:
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{c:g}" for c in BANDWIDTH_MULTS])
        ax.set_xlabel("bandwidth relative to the tuned bandwidth")
        ax.margins(x=0.05)
    axes[0].set_ylabel("test accuracy\n(mean over 5 seeds)")
    axes[0].set_title("BaM-SVGD's accuracy barely\ndepends on the bandwidth")
    axes[1].set_ylabel("posterior-mean error\n(posterior standard deviations)")
    axes[1].set_yscale("log")
    axes[1].set_title("BaM-SVGD's mean error is the\nlowest at every bandwidth")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=2.0, rect=(0, 0.08, 1, 1))
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=len(handles),
        handlelength=1.6,
        columnspacing=1.2,
    )
    panel_letters(fig, axes)
    savefig(fig, out / "fig3b_bandwidth_sensitivity.png")


def figures_only(out_override=None):
    """Redraw the figures from an existing metrics.json."""
    out = output_dir("exp3", out_override)
    m = load_json(out / "metrics.json")
    bw = {meth: {float(c): v for c, v in r.items()} for meth, r in m["bandwidth"].items()}
    figure_main(m["main"], m["iid_reference_100_draws"], out)
    figure_bandwidth(bw, out)
    print(f"Figures written to {display_path(out)}")


def timing_only(data_path=None, out_override=None):
    """Wall-clock time of each method's evaluation runs, at the tuned hyper-parameters.

    Re-runs the 5 evaluation runs of every method with the hyper-parameters
    stored in metrics.json (no tuning), one BLAS thread for every method, and
    writes timing.json and timing_log.txt. Each run's metrics are compared with
    the committed ones to confirm that the timed runs are the reported runs.
    """
    out = output_dir("exp3", out_override)
    committed = load_json(out / "metrics.json")
    tee = start_log(out, "timing_log.txt")
    try:
        with threadpool_limits(limits=1):
            X_tr, y_tr, X_va, y_va, X_te, y_te = split_data(
                Path(data_path) if data_path else DEFAULT_DATA
            )
            cache = out / "hmc_reference.npz"
            ref_mean, ref_cov, _ = hmc_reference(X_tr, y_tr, cache)
            with np.load(cache) as z:
                hmc_seconds = float(z["seconds"]) if "seconds" in z.files else None
            ev = Evaluator(X_va, y_va, X_te, y_te, ref_mean, ref_cov)
            prob = Problem(X_tr, y_tr)
            env = environment()
            print(
                f"Wall-clock time per run at the tuned hyper-parameters "
                f"({BUDGET:,} score evaluations, {N_PARTICLES} samples), one BLAS thread"
            )
            print(f"machine: {env['processor']} | {env['platform']}")
            print(f"python {env['python']}, numpy {env['numpy']}, BLAS: {env['blas']}\n")
            print(
                f"{'method':<14s} {'median (s)':>11s} {'min-max (s)':>16s}   same metrics as committed"
            )
            res = {}
            for m in METHODS:
                hp = committed["main"][m]["hyperparameters"]
                secs, worst = [], 0.0
                for s, ref_row in zip(EVAL_SEEDS, committed["main"][m]["per_seed"]):
                    t0 = time.perf_counter()
                    X = safe_run(prob, m, s, hp)
                    secs.append(time.perf_counter() - t0)
                    row = ev.metrics(X)
                    worst = max(
                        worst,
                        max(abs(row[k] - ref_row[k]) / max(abs(ref_row[k]), 1e-12) for k in row),
                    )
                res[m] = {
                    "hyperparameters": hp,
                    "seconds_per_seed": secs,
                    "seconds_median": float(np.median(secs)),
                    "max_rel_diff_vs_committed_metrics": worst,
                }
                print(
                    f"{m:<14s} {np.median(secs):>11.2f} {min(secs):>7.2f} - {max(secs):<7.2f}"
                    f"   max relative difference {worst:.1e}"
                )
            if hmc_seconds is not None:
                print(
                    f"\nHMC reference ({HMC_CHAINS} chains x {HMC_SAMPLES} draws after "
                    f"{HMC_WARMUP} warm-up, full-batch gradients): {hmc_seconds:.0f}s, "
                    "recorded when the reference was computed with --recompute-reference"
                )
            save_json(
                {"environment": env, "methods": res, "hmc_reference_seconds": hmc_seconds},
                out / "timing.json",
            )
            print(f"\nTiming written to {display_path(out)}")
    finally:
        stop_log(tee)


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--data", default=None, help=f"path to the LIBSVM file (default: {DEFAULT_DATA})"
    )
    p.add_argument("--out", default=None, help="output directory (default: results/exp3)")
    p.add_argument("--recompute-reference", action="store_true", help="rerun HMC even if cached")
    p.add_argument(
        "--figures-only", action="store_true", help="redraw the figures from metrics.json"
    )
    p.add_argument(
        "--timing-only",
        action="store_true",
        help="time the evaluation runs at the tuned hyper-parameters (writes timing.json)",
    )
    a = p.parse_args()
    if a.figures_only:
        figures_only(a.out)
    elif a.timing_only:
        timing_only(a.data, a.out)
    else:
        main(a.data, a.out, a.recompute_reference)
