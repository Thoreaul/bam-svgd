# BaM-SVGD: Stein Variational Gradient Descent Preconditioned by Batch-and-Match

[![tests](https://github.com/Thoreaul/bam-svgd/actions/workflows/tests.yml/badge.svg)](https://github.com/Thoreaul/bam-svgd/actions/workflows/tests.yml)

Final project for a graduate-level Bayesian statistics course at UC Berkeley, implemented as a tested Python package and evaluated under a fully tuned, budget-matched experimental protocol.

**Idea.** Stein variational gradient descent (SVGD) is a particle method whose behaviour depends on its kernel and step size, both of which are hard to set when the posterior is ill-conditioned. Batch-and-Match (BaM) is a score-based Gaussian VI method that fits a full covariance using only gradients of log p and converges exponentially fast on Gaussian targets. BaM-SVGD uses the BaM fit $\mathcal N(\mu^\*, \Sigma^\*)$ twice: to **initialise** the particles and to **precondition** SVGD with the metric $\Sigma^\*$. No Hessians are needed.

**Findings in brief** (every hyper-parameter of every method tuned, including the kernel bandwidth):

- **Conditioning.** BaM-SVGD's error, and even its tuned step size and bandwidth, are *identical* for condition numbers from 1 to 1000, an empirical confirmation of its affine invariance. Every other SVGD variant has to be re-tuned as $\kappa$ grows and still loses accuracy: at $\kappa = 1000$ the best of them is 3.7 times less accurate. On well-conditioned targets, AdaGrad and Hessian-preconditioned SVGD are slightly better. In 10 dimensions BaM-SVGD is the most accurate method tested; in 50, SVGD with the exact Hessian is slightly better.
- **Multimodality.** On a flat-topped unimodal mixture, BaM-SVGD and vanilla SVGD are equally accurate. On two well-separated modes, BaM's warm-up fits a single component; started away from the target's centre of symmetry, BaM-SVGD still covers both modes up to a half-separation of 2.5 standard deviations and in half of the runs at 3, where vanilla SVGD never does, but it fails at 4. AdaGrad SVGD is the most robust method here.
- **Real data.** On Bayesian logistic regression (Covertype, $d = 55$) with a matched budget of mini-batch gradients, BaM-SVGD ties the best methods on predictive metrics, is as close to the HMC posterior mean as ADVI and 4–5 times closer than any other SVGD variant, and is the only method accurate in both the mean and the marginal spreads.

---

## Method

**Stage 1: BaM warm-up.** Run BaM (Cai et al., 2024, Algorithm 1) from $\mathcal N(0, I)$. Each iteration draws $B$ samples, evaluates their scores and solves the closed-form proximal update

$$
\Sigma_{t+1} = 2V\left(I + (I + 4UV)^{1/2}\right)^{-1},\qquad
\mu_{t+1} = \frac{\mu_t}{1+\lambda_t} + \frac{\lambda_t}{1+\lambda_t}\left(\Sigma_{t+1}\bar g + \bar z\right),
$$

where $U, V$ are built from the batch means and covariances of the samples $z_b$ and scores $g_b$ ([`bam.py`](src/bamsvgd/bam.py)).

**Stage 2: preconditioned SVGD.** Draw $n$ particles from $\mathcal N(\mu^\*, \Sigma^\*)$ and iterate

$$
x_i \leftarrow x_i + \varepsilon\,\Sigma^\*\phi(x_i),\qquad
\phi(x_i) = \frac1n\sum_{j=1}^n\left[k(x_j,x_i)\,\nabla\log p(x_j) + \nabla_{x_j}k(x_j,x_i)\right],
$$

with $k(x,y) = \exp\left(-(x-y)^\top(\Sigma^\*)^{-1}(x-y)/h\right)$ and $h$ set by the median heuristic in the same metric ([`pipeline.py`](src/bamsvgd/pipeline.py)).

**Why it works (whitening).** With $y = (\Sigma^\*)^{-1/2}x$, stage 2 is *exactly* vanilla SVGD with the same RBF kernel on the whitened target $\tilde p(y) \propto p\left((\Sigma^\*)^{1/2}y\right)$. For a Gaussian target $\mathcal N(0,\Sigma)$ the whitened target is $\mathcal N(0, M)$ with $M = (\Sigma^\*)^{-1/2}\Sigma(\Sigma^\*)^{-1/2}$, so the conditioning that matters is $\kappa(M)$, not $\kappa(\Sigma)$; if $\lVert M - I\rVert_\text{op} \le \delta < 1$ then $\kappa(M) \le (1+\delta)/(1-\delta)$. The change of variables is the constant-preconditioner case of matrix-valued-kernel SVGD (Wang et al., 2019); BaM supplies a gradient-only $\Sigma^\*$ with small $\delta$. Both facts are checked in the test suite (`test_whitening_equivalence`, `test_preconditioned_svgd_with_exact_preconditioner_is_affine_invariant`).

---

## Experimental protocol

- **One implementation, one kernel convention.** Every SVGD variant runs through the same function with kernel $\exp(-r^2/h)$ in its own metric, with $h$ equal to a tuned multiple of the median heuristic.
- **Every hyper-parameter is tuned for every method**: step size, kernel bandwidth, BaM's $\lambda$, ADVI's learning rate. Tuning is done separately for each target on a grid, using seeds (or, on real data, a validation set) disjoint from those used for reporting, and with the same statistic that is reported. Tuned values that sit on the edge of their grid are listed under Limitations.
- **No favourable starting points.** Where a target is symmetric, methods are also started away from its centre of symmetry (Experiment 2).
- **Matched budgets** in score (gradient) evaluations.
- **Baselines.** Vanilla SVGD; SVGD with the AdaGrad-style step adaptation of Liu & Wang's reference code; SVGD preconditioned by the particles' own covariance; matrix-kernel SVGD with the averaged Hessian as preconditioner (Wang et al., 2019); BaM alone; mean-field ADVI.

## Results

### Experiment 1: ill-conditioned Gaussians ([`exp1_conditioning.py`](experiments/exp1_conditioning.py))

Target $\mathcal N(0,\Sigma)$; 5,000 score evaluations, $n = 100$. The metric is the affine-invariant covariance error $\lVert\Sigma^{-1/2}\hat\Sigma\Sigma^{-1/2} - I\rVert_F$, which weighs all principal directions equally (100 iid draws from the target give about 0.24 in 2D). Step size and bandwidth tuned per method and target. Each cell is the median over 10 seeds with the interquartile range in parentheses, to 2 significant figures; diverged runs count as infinitely bad. **Bold**: the lowest median in the row, and every method whose interquartile range overlaps that method's.

| κ (d = 2) | SVGD | SVGD-AdaGrad | SVGD-empirical | Hessian-SVGD | BaM | BaM-SVGD |
|---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 0.046 (0.043–0.048) | **0.037 (0.035–0.039)** | 0.047 (0.043–0.049) | 0.046 (0.043–0.048) | 0.21 (0.19–0.27) | 0.046 (0.044–0.049) |
| 10 | **0.058 (0.034–0.068)** | **0.039 (0.031–0.051)** | 0.10 (0.098–0.11) [1/10 div.] | **0.038 (0.037–0.040)** | 0.21 (0.19–0.27) | 0.046 (0.044–0.049) |
| 100 | 0.10 (0.069–0.14) | 0.083 (0.056–0.098) | 0.56 (0.37–0.77) [1/10 div.] | 0.25 (0.23–0.30) | 0.21 (0.19–0.27) | **0.046 (0.044–0.049)** |
| 1000 | 0.17 (0.13–0.21) | 0.20 (0.19–0.28) | 9.0 (7.1–∞) [3/10 div.] | 0.20 (0.17–0.25) | 0.21 (0.19–0.27) | **0.046 (0.044–0.049)** |

BaM-SVGD's per-seed errors, and its tuned step size and bandwidth (3 and ×4), are the same at every $\kappa$: it needs no re-tuning as the target becomes ill-conditioned. Every other SVGD variant has to change its hyper-parameters with $\kappa$ (vanilla SVGD's step goes from 3 to 0.01) and still loses accuracy: at $\kappa = 1000$ the best of them is 3.7 times less accurate than BaM-SVGD. On well-conditioned targets, other variants are slightly more accurate: AdaGrad SVGD at $\kappa = 1$, and AdaGrad SVGD and Hessian-SVGD at $\kappa = 10$. At $\kappa \le 10$ every SVGD variant beats BaM's own iid samples (0.21), because 100 SVGD particles approximate the target better than 100 independent draws. Hessian-SVGD uses the *exact* preconditioner $\Sigma^{-1}$ here, yet loses accuracy at large $\kappa$ because it starts from $\mathcal N(0, I)$, which in its whitened coordinates is very far from the target; BaM-SVGD's advantage comes from the combination of initialisation and metric.

| d (κ = 100) | SVGD | SVGD-AdaGrad | SVGD-empirical | Hessian-SVGD | BaM | BaM-SVGD | 100 iid draws (expected) |
|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 10 | 1.9 (1.8–6.0) | 0.84 (0.81–0.96) | 1.6 (1.5–1.7) [1/10 div.] | 0.60 (0.44–0.84) | 1.0 (0.88–1.1) | **0.35 (0.34–0.35)** | 1.0 |
| 50 | 5.2 (5.2–5.2) | 4.7 (4.6–4.7) | 4.1 (4.0–4.1) | **2.1 (2.1–2.2)** | 5.0 (4.9–5.1) | 2.5 (2.5–2.5) | 5.0 |

In 50 dimensions, Hessian-SVGD with the exact Hessian is slightly more accurate than BaM-SVGD, which has to estimate its metric from 1,000 score evaluations.

<p align="center"><img src="results/exp1/fig1b_trajectories_kappa1000.png" width="75%"></p>

<p align="center"><sub><b>Figure 1.</b> Whitened covariance error of the particles against the number of score evaluations at κ = 1000 (d = 2, 100 particles), median over 10 seeds at each method's tuned step size and bandwidth. BaM-SVGD's curve starts after its BaM warm-up of 1,000 score evaluations (dotted vertical line). Dashed line: BaM's final error with 100 iid samples from its fitted Gaussian.</sub></p>

### Experiment 2: Gaussian mixtures ([`exp2_mixtures.py`](experiments/exp2_mixtures.py))

Both targets are symmetric about the origin, so a method started from $\mathcal N(0, I)$ starts exactly at the centre of symmetry, which favours particle methods on bimodal targets. Every method is therefore run from three starting points $m_0 \in \{(0,0), (2,1), (-3,2)\}$: SVGD's initial particles and BaM's initial Gaussian (also inside BaM-SVGD) are $\mathcal N(m_0, I)$. Step size (0.01 to 300) and bandwidth multiplier (1/32 to 8) are tuned for each target and starting point. Metric: sliced $W_2$ to 5,000 target samples, median over 10 seeds.

**(a) Flat-topped mixture** $\tfrac13\sum_{k\in\{-1,0,1\}}\mathcal N((2k,0), I)$, whose density has a single mode:

Median and interquartile range over the 30 runs (3 starting points × 10 seeds), to 3 decimals; **bold** as in Experiment 1:

| SVGD | SVGD-AdaGrad | BaM | BaM-init-only SVGD | BaM-SVGD |
|:---:|:---:|:---:|:---:|:---:|
| 0.201 (0.196–0.205) | **0.193 (0.190–0.196)** | 0.431 (0.328–0.551) | **0.193 (0.182–0.201)** | **0.190 (0.186–0.195)** |

BaM-based methods are almost unaffected by the starting point because BaM converges to the same Gaussian from each of them. Paired over the 30 (start, seed) runs, BaM-SVGD minus SVGD is $-0.001 \pm 0.005$ (mean ± standard error): the difference is not significant.

**(b) Separation sweep**, two components at $(\pm a, 0)$ with unit variance (bimodal for $a > 1$). Number of runs (out of 20, the two off-centre starts pooled) with at least 30% of the particles in each mode; these are counts, so no interval is given.

| a | SVGD | SVGD-AdaGrad | BaM | BaM-SVGD |
|---:|:---:|:---:|:---:|:---:|
| ≤ 1.5 | 20 | 20 | 20 | 20 |
| 2 | 20 | 20 | 0 | 20 |
| 2.5 | 20 | 20 | 0 | 20 |
| 3 | 0 | 20 | 0 | 10 |
| 4 | 0 | 20 | 0 | 0 |

<p align="center"><img src="results/exp2/fig2b_separation_sweep.png" width="100%"></p>

<p align="center"><sub><b>Figure 2.</b> Two-component mixture with components at (±a, 0). <b>a, b</b>: sliced W2 to the target against the half-separation a, median and interquartile range over 10 seeds from the centre start (a) and over 20 runs from the two off-centre starts (b), each method at its tuned settings. <b>c</b>: variance of BaM's fitted Gaussian along the axis of the modes, relative to the target's, median over 10 seeds of BaM started at the origin; dashed line: the same ratio for a single component; dotted line: the target.</sub></p>

From $a = 2$ on, BaM's fit shrinks to a single component (right panel: its variance along the mode axis approaches that of one component, $1/(1+a^2)$ of the target's). BaM-SVGD starts from that fit but its SVGD stage still moves half of the particles to the other mode up to $a = 2.5$, and in half of the runs at $a = 3$; at $a = 4$ it stays in one mode. Vanilla SVGD covers both modes for every $a$ only when it starts exactly at the centre of symmetry (left panel); from the off-centre starts it fails from $a = 3$ on. SVGD with AdaGrad step sizes covers both modes from every start. In this regime the tuned kernels are very narrow (often the smallest bandwidth on the grid), where SVGD behaves increasingly like independent gradient ascent of the particles.

### Experiment 3: Bayesian logistic regression on Covertype ([`exp3_covertype.py`](experiments/exp3_covertype.py))

Posterior over $\beta\in\mathbb R^{55}$ (54 features + intercept, $\mathcal N(0, I)$ prior), 40,000 training rows, 5,000 validation rows (tuning only), 5,000 test rows. Every method gets **35,000 score evaluations** on mini-batches of 200 and returns 100 samples. Ground truth: 4 chains of full-batch HMC (max split-$\hat R$ = 1.007, min ESS = 1,037). Hyper-parameters (step size, bandwidth, $\lambda$, learning rate) tuned on validation log-likelihood. Each cell is the mean ± standard deviation over 5 seeds; each column uses one number of decimals, chosen so that the standard deviations are resolved. Time is the median over the 5 runs with the range in parentheses. **Bold**: the best mean in the column, and every method within one standard deviation of it (using the larger of the two standard deviations); the bias and time columns are not ranked.

| Method | Mean error ↓ | Marginal-sd error ↓ | Marginal-sd bias | Test accuracy ↑ | Test log-lik. ↑ | Time per run (s) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| SVGD | 49.6 ± 9.6 | 1.209 ± 0.003 | +1.207 ± 0.003 | 0.713 ± 0.021 | −0.5593 ± 0.0096 | 0.25 (0.24–0.25) |
| SVGD-AdaGrad | 45.3 ± 2.4 | 0.876 ± 0.012 | +0.828 ± 0.016 | 0.713 ± 0.006 | −0.5541 ± 0.0030 | 0.28 (0.26–0.29) |
| Hessian-SVGD | 39.7 ± 2.5 | 1.285 ± 0.020 | +1.281 ± 0.020 | 0.740 ± 0.002 | −0.5367 ± 0.0034 | 0.38 (0.38–0.43) |
| BaM-SVGD | **9.5 ± 1.0** | **0.166 ± 0.019** | −0.150 ± 0.021 | **0.746 ± 0.003** | **−0.5308 ± 0.0005** | 0.40 (0.40–0.41) |
| BaM | 17.9 ± 1.5 | **0.169 ± 0.024** | +0.103 ± 0.025 | **0.746 ± 0.005** | −0.5337 ± 0.0018 | 0.61 (0.61–0.62) |
| ADVI (mean-field) | **9.0 ± 3.1** | 1.044 ± 0.022 | −1.026 ± 0.021 | **0.745 ± 0.003** | **−0.5307 ± 0.0007** | 1.25 (1.24–1.33) |
| 100 iid draws from the HMC moments | 0.75 | 0.058 | −0.001 | 0.747 | −0.5298 | |

**Mean error** is the Mahalanobis distance between the estimated and the HMC posterior mean, $\lVert\Sigma_\text{HMC}^{-1/2}(\hat\mu - \mu_\text{HMC})\rVert$, i.e. measured in posterior standard deviations. **Marginal-sd error** is the average over the 55 coordinates of $\lvert\log(\hat\sigma_j/\sigma_{\text{HMC},j})\rvert$ (0 = exact marginal spreads); **marginal-sd bias** is the same average without the absolute value (negative = too narrow, positive = too wide).

BaM-SVGD is the only method that is accurate in both the mean and the marginal spreads: it is as close to the posterior mean as ADVI, about 4–5 times closer than any other SVGD variant, and its spreads are as accurate as BaM's. Mean-field ADVI matches it on the mean and on predictive metrics but under-disperses by a factor of about $e$; the SVGD variants started from $\mathcal N(0, I)$ remain too wide. With mini-batch gradients, no method gets within a few posterior standard deviations of the posterior mean at this budget (the posterior is very concentrated with $N = 40{,}000$).

**Time per run** is the wall-clock time of the 5 evaluation runs at the tuned settings, with one BLAS thread for every method ([`results/exp3/timing_log.txt`](results/exp3/timing_log.txt), which also records the machine). It complements the matched budget of score evaluations: at the same budget, a BaM-SVGD run costs 1.6 times as much time as a vanilla SVGD run, and less than BaM alone or ADVI, whose many small steps carry more per-step overhead in this pure-NumPy implementation. The HMC reference took 227 s, several hundred times longer than any of the approximate methods.

<p align="center"><img src="results/exp3/fig3a_posterior_accuracy.png" width="90%"></p>

<p align="center"><sub><b>Figure 3.</b> Accuracy of each method's 100 samples against the HMC posterior on Covertype, mean ± standard deviation over 5 seeds at a matched budget of 35,000 mini-batch score evaluations. <b>a</b>: mean error, in posterior standard deviations. <b>b</b>: marginal-sd error. Dotted lines: 100 iid draws from a Gaussian with the HMC mean and covariance. Both axes are logarithmic.</sub></p>

Bandwidth sensitivity around the tuned settings (test accuracy for bandwidths ×0.1 to ×100 the tuned one): BaM-SVGD 0.742–0.746, Hessian-SVGD 0.721–0.740, SVGD-AdaGrad 0.704–0.713, vanilla SVGD 0.653–0.713. Full tables are in [`results/exp3/log.txt`](results/exp3/log.txt).

---

## Limitations

- BaM-SVGD inherits the single-Gaussian warm-up; on well-separated modes ($a = 4$ in Experiment 2b) it stays in one mode, and SVGD with AdaGrad step sizes is more robust.
- Tuned values on the edge of their grids: Hessian-SVGD's step size (10, the largest value) at $\kappa \ge 100$ in Experiment 1; in Experiment 2, the smallest bandwidth (1/32) for several methods on well-separated modes and the largest (8) for the BaM-initialised methods on near-Gaussian targets; vanilla SVGD on Covertype (step $10^{-4}$, bandwidth ×8), where a check beyond the grid (steps down to $10^{-5}$, bandwidths up to ×128) found no better validation log-likelihood.
- Hessian-SVGD's Hessian evaluations are not charged to its budget of score evaluations, which favours it; its time per run in Experiment 3 includes them.
- Gaussian targets in Experiment 1 are synthetic; Experiment 3 uses a single real posterior.

---

## Reproducing the results

Requires Python ≥ 3.10.

```bash
git clone https://github.com/Thoreaul/bam-svgd.git
cd bam-svgd
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python scripts/download_data.py                  # Covertype, 8 MB, SHA-256 checked

python -m experiments.exp1_conditioning          # ~5 min
python -m experiments.exp2_mixtures              # ~15 min on 2 cores
python -m experiments.exp3_covertype             # ~6 min (+4 min for HMC if the cached reference is removed)
python -m experiments.exp3_covertype --timing-only   # <1 min, timings depend on the machine

pytest -m "not slow"                             # unit tests (seconds)
pytest                                           # + full reproduction of every reported number (~30 min)
```

Each script writes `log.txt`, `metrics.json` and figures to `results/expN/`; `--figures-only` redraws the figures from an existing `metrics.json` in seconds.

## Repository layout

```
src/bamsvgd/                the library
  bam.py                    Batch-and-Match (closed-form proximal updates)
  kernels.py                RBF / Mahalanobis kernels, median heuristic, SVGD direction
  svgd.py                   vanilla, AdaGrad, preconditioned, empirical- and Hessian-preconditioned SVGD
  pipeline.py               BaM-SVGD (warm-up + preconditioned SVGD)
  advi.py                   mean-field ADVI baseline (Adam)
  hmc.py                    multi-chain HMC with split-R-hat / ESS (reference posteriors only)
  targets.py                scores: Gaussian, Gaussian mixture, Bayesian logistic regression (+ Hessian)
  metrics.py                covariance errors, Gaussian / sliced W2, mode and predictive metrics
experiments/                the three experiments (configuration at the top of each file)
results/                    logs, per-seed metrics, figures, cached HMC reference
scripts/download_data.py    data download with checksum
tests/                      unit tests and regression tests of the reported results
```

## Implementation notes

- **Determinism.** All randomness comes from explicitly seeded `numpy.random.Generator` objects passed into the library; the library has no global random state.
- **Numerical safeguards.** Covariances are symmetrised after every BaM step; small ridges ($10^{-12}$ to $10^{-6}$, listed in each script) are added before factorisations. Pairwise Mahalanobis distances use $x_i^\top A x_i + x_j^\top A x_j - 2x_i^\top A x_j$, verified against the direct formula in the tests.
- **Divergence.** Runs that raise a linear-algebra error or produce non-finite particles are counted and reported as diverged, never dropped.

## References

- Cai, D., Modi, C., Pillaud-Vivien, L., Margossian, C. C., Gower, R. M., Blei, D. M., & Saul, L. K. (2024). Batch and match: black-box variational inference with a score-based divergence. *ICML*.
- Liu, Q., & Wang, D. (2016). Stein variational gradient descent: a general purpose Bayesian inference algorithm. *NeurIPS*.
- Wang, D., Tang, Z., Bajaj, C., & Liu, Q. (2019). Stein variational gradient descent with matrix-valued kernels. *NeurIPS*.
- Kucukelbir, A., Tran, D., Ranganath, R., Gelman, A., & Blei, D. M. (2017). Automatic differentiation variational inference. *JMLR*.
- Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A., & Rubin, D. B. (2013). *Bayesian Data Analysis*, 3rd ed.
- Covertype data: Blackard, J. A., & Dean, D. J. (1999), via the LIBSVM data repository (Chang & Lin).

## License

MIT, see [LICENSE](LICENSE).
