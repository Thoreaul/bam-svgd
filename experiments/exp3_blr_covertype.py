"""Experiment 3: Bayesian logistic regression on Covertype (LIBSVM binary, scaled).

Posterior: p(beta | X, y) ∝ N(beta; 0, I) prod_i sigmoid(y_i beta^T x_i), with an
intercept prepended, so d = 55. We subsample N = 50,000 rows and split 80/20.

Part (a), kernel-bandwidth sensitivity. Multiply the median-heuristic
bandwidth by {0.1, 1, 10, 100} and compare vanilla SVGD (Euclidean kernel)
with BaM-SVGD (Mahalanobis kernel in the Sigma* metric). No AdaGrad is used,
so that the effect of the kernel itself is visible.

Part (b), warm-up robustness. Compare BaM over its regularisation lambda with
mean-field ADVI (Adam) over its learning rate, at a matched budget of 15,000
score evaluations.

All score evaluations use mini-batches of 200 rows.

Usage:
    python scripts/download_data.py            # once, 8 MB
    python experiments/exp3_blr_covertype.py [--data PATH] [--out DIR]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from sklearn.datasets import load_svmlight_file
from sklearn.linear_model import LogisticRegression

from _common import (
    REPO_ROOT,
    display_path,
    output_dir,
    plt,
    save_json,
    savefig,
    start_log,
    stop_log,
)
from bamsvgd import bam_svgd, run_advi, run_bam, run_svgd
from bamsvgd.metrics import predictive_accuracy, predictive_log_likelihood
from bamsvgd.targets import blr_log_posterior, blr_score

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DEFAULT_DATA = REPO_ROOT / "data" / "covtype.libsvm.binary.scale.bz2"
N_SUBSAMPLE = 50_000
TRAIN_FRACTION = 0.8
DATA_SEED = 42
ALPHA_PRIOR = 1.0

N_PARTICLES = 100
SCORE_BATCH = 200  # mini-batch size of every score evaluation
BAM_BATCH = 50  # BaM samples per iteration
BAM_LAMBDA = 5.0  # default constant lambda (see part b for the sweep)
T_BAM = 300
T_SVGD = 200
STEP_VANILLA = 5e-4  # vanilla SVGD (no preconditioner)
STEP_BAM_SVGD = 0.1  # BaM-SVGD (Sigma* rescales the update)
JITTER = 1e-6  # ridge on Sigma* for sampling and for the kernel metric
BAM_CHOL_JITTER = 1e-8
T_ADVI = 15_000  # = T_BAM * BAM_BATCH, matched budget
N_SEEDS = 3

BANDWIDTH_MULTS = [0.1, 1.0, 10.0, 100.0]
BAM_LAMBDAS = {"lambda=0.5": 0.5, "lambda=1": 1.0, "lambda=5": 5.0, "lambda=50": 50.0}
ADVI_LRS = {"lr=1e-3": 1e-3, "lr=1e-2": 1e-2, "lr=1e-1": 1e-1}

# Seed offsets of the original study (kept so the published numbers are reproduced).
OFFSET_SCORE, OFFSET_VANILLA_INIT, OFFSET_BAM_SVGD_INIT, OFFSET_SAMPLES = 100, 1, 2, 10

COLORS = {"SVGD-vanilla": "#d62728", "BaM-SVGD": "#1f77b4", "BaM": "#2ca02c", "ADVI": "#ff7f0e"}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_data(path: Path):
    """Load, subsample, add an intercept and split. Labels are mapped to {-1, +1}."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python scripts/download_data.py` first.")
    X_all, y_all = load_svmlight_file(str(path))
    X_all = X_all.toarray().astype(np.float64)
    y_all = np.where(y_all == 1, 1, -1).astype(np.int64)

    rng = np.random.default_rng(DATA_SEED)
    idx = rng.choice(X_all.shape[0], N_SUBSAMPLE, replace=False)
    X, y = X_all[idx], y_all[idx]
    X = np.concatenate([np.ones((N_SUBSAMPLE, 1)), X], axis=1)
    perm = rng.permutation(N_SUBSAMPLE)
    n_train = int(TRAIN_FRACTION * N_SUBSAMPLE)
    return (X[perm[:n_train]], y[perm[:n_train]], X[perm[n_train:]], y[perm[n_train:]], X_all.shape)


# ---------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------
class Problem:
    def __init__(self, X_train, y_train):
        self.X, self.y = X_train, y_train
        self.d = X_train.shape[1]

    def score(self, seed: int):
        """Mini-batch score with its own index stream, seeded by ``seed + 100``."""
        return blr_score(
            self.X, self.y, ALPHA_PRIOR, SCORE_BATCH, np.random.default_rng(seed + OFFSET_SCORE)
        )

    def svgd_vanilla(self, seed, bandwidth_mult=1.0):
        X0 = np.random.default_rng(seed + OFFSET_VANILLA_INIT).standard_normal(
            (N_PARTICLES, self.d)
        )
        X = run_svgd(self.score(seed), X0, T_SVGD, STEP_VANILLA, bandwidth_mult=bandwidth_mult)
        return X, T_SVGD * N_PARTICLES

    def bam_svgd(self, seed, bandwidth_mult=1.0, lam=BAM_LAMBDA):
        # The BaM and SVGD stages use two score objects with identical seeds, i.e.
        # the same sequence of mini-batch indices, exactly as in the original study.
        res = bam_svgd(
            self.score(seed),
            svgd_score_fn=self.score(seed),
            dim=self.d,
            n_particles=N_PARTICLES,
            bam_iters=T_BAM,
            bam_batch_size=BAM_BATCH,
            bam_lambda=lam,
            svgd_iters=T_SVGD,
            step_size=STEP_BAM_SVGD,
            rng_bam=np.random.default_rng(seed),
            rng_init=np.random.default_rng(seed + OFFSET_BAM_SVGD_INIT),
            bam_chol_jitter=BAM_CHOL_JITTER,
            init_jitter=JITTER,
            metric_jitter=JITTER,
            bandwidth_mult=bandwidth_mult,
        )
        return res.X, res.n_grads, res.mu_star

    def bam_only(self, seed, lam=BAM_LAMBDA):
        res = run_bam(
            self.score(seed),
            np.zeros(self.d),
            np.eye(self.d),
            T_BAM,
            BAM_BATCH,
            lam,
            np.random.default_rng(seed),
            chol_jitter=BAM_CHOL_JITTER,
        )
        L = np.linalg.cholesky(res.Sigma + JITTER * np.eye(self.d))
        X = (
            res.mu
            + np.random.default_rng(seed + OFFSET_SAMPLES).standard_normal((N_PARTICLES, self.d))
            @ L.T
        )
        return X, res.n_grads, res.mu

    def advi(self, seed, lr=1e-2):
        res = run_advi(self.score(seed), self.d, T_ADVI, lr, np.random.default_rng(seed))
        X = (
            res.mu
            + np.random.default_rng(seed + OFFSET_SAMPLES).standard_normal((N_PARTICLES, self.d))
            * res.sigma
        )
        return X, res.n_grads, res.mu


def _cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main(data_path=None, out_override=None):
    out = output_dir("exp3", out_override)
    tee = start_log(out)
    summary = {}
    try:
        X_tr, y_tr, X_te, y_te, full_shape = load_data(
            Path(data_path) if data_path else DEFAULT_DATA
        )
        print(f"Loaded Covertype: {full_shape[0]} x {full_shape[1]}; subsample N = {N_SUBSAMPLE}")
        print(f"N_train = {len(y_tr)}, N_test = {len(y_te)}, d_beta = {X_tr.shape[1]}")
        print(
            f"class balance (train): +1 = {(y_tr == 1).mean():.3f}, -1 = {(y_tr == -1).mean():.3f}"
        )

        # MAP reference: L2-regularised logistic regression with C = 1 is the posterior
        # mode for prior precision alpha = 1 (the intercept is penalised too, as in the prior).
        clf = LogisticRegression(C=1.0 / ALPHA_PRIOR, fit_intercept=False, max_iter=1000).fit(
            X_tr, y_tr
        )
        beta_map = clf.coef_.ravel()
        map_acc = float(clf.score(X_te, y_te))
        print(
            f"\nMAP test accuracy (sklearn): {map_acc:.4f}, ||beta_MAP|| = {np.linalg.norm(beta_map):.2f}"
        )
        g0 = blr_score(X_tr, y_tr, ALPHA_PRIOR)(np.zeros(X_tr.shape[1]))
        print(f"||grad log p(0)|| = {np.linalg.norm(g0):.1f} (full data)")
        print(
            f"log p(0) = {blr_log_posterior(np.zeros(X_tr.shape[1]), X_tr, y_tr):.1f}, "
            f"log p(beta_MAP) = {blr_log_posterior(beta_map, X_tr, y_tr):.1f}"
        )
        summary["map"] = {"test_accuracy": map_acc, "beta_norm": np.linalg.norm(beta_map)}

        prob = Problem(X_tr, y_tr)

        def evaluate(X):
            return predictive_accuracy(X_te, y_te, X), predictive_log_likelihood(X_te, y_te, X)

        # ---------------- Smoke test ----------------
        print("\nSmoke test (seed 0, default settings)")
        smoke = {}
        for name, fn in [
            ("SVGD-vanilla", lambda: prob.svgd_vanilla(0)),
            ("BaM-SVGD", lambda: prob.bam_svgd(0)),
            ("BaM only", lambda: prob.bam_only(0)),
            ("ADVI", lambda: prob.advi(0)),
        ]:
            t0 = time.time()
            res = fn()
            acc, ll = evaluate(res[0])
            smoke[name] = {"accuracy": acc, "log_lik": ll, "n_grads": res[1]}
            if len(res) > 2:
                smoke[name]["cos_mean_vs_map"] = _cos(
                    res[0].mean(0) if name == "BaM-SVGD" else res[2], beta_map
                )
            print(
                f"  {name:<13s} acc = {acc:.4f}, log-lik = {ll:.4f}, grads = {res[1]:>6d}, time = {time.time() - t0:.1f}s"
            )
        print("Cosine similarity with beta_MAP:")
        for name, key in [
            ("BaM mean", "BaM only"),
            ("ADVI mean", "ADVI"),
            ("BaM-SVGD particle mean", "BaM-SVGD"),
        ]:
            print(f"  {name:<24s} {smoke[key]['cos_mean_vs_map']:.4f}")
        summary["smoke_test_seed0"] = smoke

        # ---------------- Part (a) ----------------
        print(f"\nPart (a): bandwidth multipliers {BANDWIDTH_MULTS}, {N_SEEDS} seeds")
        sweep_a = {"SVGD-vanilla": {}, "BaM-SVGD": {}}
        t0 = time.time()
        for mult in BANDWIDTH_MULTS:
            rows = {"SVGD-vanilla": [], "BaM-SVGD": []}
            for s in range(N_SEEDS):
                rows["SVGD-vanilla"].append(evaluate(prob.svgd_vanilla(s, mult)[0]))
                rows["BaM-SVGD"].append(evaluate(prob.bam_svgd(s, mult)[0]))
            for k, v in rows.items():
                v = np.array(v)
                sweep_a[k][mult] = {"acc": v[:, 0], "log_lik": v[:, 1]}
            va, ba = sweep_a["SVGD-vanilla"][mult], sweep_a["BaM-SVGD"][mult]
            print(
                f"mult={mult:>6.1f}:  vanilla acc={va['acc'].mean():.4f}+-{va['acc'].std():.4f} "
                f"(ll={va['log_lik'].mean():+.3f}),  BaM-SVGD acc={ba['acc'].mean():.4f}+-{ba['acc'].std():.4f} "
                f"(ll={ba['log_lik'].mean():+.3f})  [{time.time() - t0:.0f}s]"
            )
        print("(mean +- std over seeds, population std)")
        for k in sweep_a:
            acc = np.array([sweep_a[k][m]["acc"].mean() for m in BANDWIDTH_MULTS])
            ll = np.array([sweep_a[k][m]["log_lik"].mean() for m in BANDWIDTH_MULTS])
            print(
                f"{k}: range across bandwidths: accuracy {np.ptp(acc):.4f}, log-lik {np.ptp(ll):.3f}"
            )
        summary["part_a_bandwidth"] = sweep_a

        # ---------------- Part (b) ----------------
        print(
            f"\nPart (b): warm-up robustness, matched budget of {T_BAM * BAM_BATCH} score evaluations"
        )
        sweep_b = {"BaM": {}, "ADVI": {}}
        t0 = time.time()
        for label, lam in BAM_LAMBDAS.items():
            v = np.array([evaluate(prob.bam_only(s, lam)[0]) for s in range(N_SEEDS)])
            sweep_b["BaM"][label] = {"acc": v[:, 0], "log_lik": v[:, 1]}
            print(
                f"BaM  {label:<14s}: acc={v[:, 0].mean():.4f}+-{v[:, 0].std():.4f}, "
                f"ll={v[:, 1].mean():+.3f}  [{time.time() - t0:.0f}s]"
            )
        for label, lr in ADVI_LRS.items():
            v = np.array([evaluate(prob.advi(s, lr)[0]) for s in range(N_SEEDS)])
            sweep_b["ADVI"][label] = {"acc": v[:, 0], "log_lik": v[:, 1]}
            print(
                f"ADVI {label:<14s}: acc={v[:, 0].mean():.4f}+-{v[:, 0].std():.4f}, "
                f"ll={v[:, 1].mean():+.3f}  [{time.time() - t0:.0f}s]"
            )
        summary["part_b_warmup"] = sweep_b
        save_json(summary, out / "metrics.json")

        figure_3a(sweep_a, map_acc, out)
        figure_3b(sweep_b, map_acc, out)
        print(f"\nFigures and metrics written to {display_path(out)}")
    finally:
        stop_log(tee)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def figure_3a(sweep_a, map_acc, out):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.log10(BANDWIDTH_MULTS)
    for ax, key, ylabel in [
        (axes[0], "acc", "Test accuracy"),
        (axes[1], "log_lik", "Test log-likelihood"),
    ]:
        for name, res in sweep_a.items():
            ax.errorbar(
                x,
                [res[m][key].mean() for m in BANDWIDTH_MULTS],
                yerr=[res[m][key].std() for m in BANDWIDTH_MULTS],
                marker="o",
                markersize=8,
                capsize=4,
                color=COLORS[name],
                label=name,
                linewidth=2,
            )
        if key == "acc":
            ax.axhline(
                map_acc, color="gray", linestyle="--", alpha=0.6, label=f"MAP = {map_acc:.3f}"
            )
        ax.set_xticks(x)
        ax.set_xticklabels([f"{m:g}" for m in BANDWIDTH_MULTS])
        ax.set_xlabel(r"bandwidth multiplier $h / h_{\mathrm{med}}$")
        ax.set_ylabel(ylabel)
        ax.legend(loc="lower left")
    axes[0].set_title("Test accuracy vs. bandwidth")
    axes[1].set_title("Test log-likelihood vs. bandwidth")
    fig.suptitle(
        "Figure 3a: kernel-bandwidth sensitivity on Covertype (mean ± std over 3 seeds)", y=1.02
    )
    fig.tight_layout()
    savefig(fig, out / "fig3a_bandwidth_sensitivity.png")


def figure_3b(sweep_b, map_acc, out):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, name, title in [
        (axes[0], "BaM", r"BaM across $\lambda$"),
        (axes[1], "ADVI", "ADVI (Adam) across learning rates"),
    ]:
        labels = list(sweep_b[name])
        ax.bar(
            np.arange(len(labels)),
            [sweep_b[name][k]["acc"].mean() for k in labels],
            yerr=[sweep_b[name][k]["acc"].std() for k in labels],
            capsize=4,
            color=COLORS[name],
            alpha=0.75,
            edgecolor="k",
        )
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=10)
        ax.axhline(map_acc, color="gray", linestyle="--", alpha=0.6, label=f"MAP = {map_acc:.3f}")
        ax.set_ylim(0.65, 0.80)
        ax.set_ylabel("Test accuracy")
        ax.set_title(title)
        ax.legend(loc="lower right")
    fig.suptitle(
        "Figure 3b: warm-up robustness on Covertype (15,000 score evaluations each)", y=1.02
    )
    fig.tight_layout()
    savefig(fig, out / "fig3b_warmup_robustness.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--data", default=None, help=f"path to the LIBSVM file (default: {DEFAULT_DATA})"
    )
    p.add_argument("--out", default=None, help="output directory (default: results/exp3)")
    a = p.parse_args()
    main(a.data, a.out)
