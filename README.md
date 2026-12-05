# BaM-SVGD: Stein Variational Gradient Descent Preconditioned by Batch-and-Match

[![tests](https://github.com/Thoreaul/bam-svgd/actions/workflows/tests.yml/badge.svg)](https://github.com/Thoreaul/bam-svgd/actions/workflows/tests.yml)

Final project for a graduate-level Bayesian statistics course at UC Berkeley, re-implemented as a tested Python package and re-evaluated under a stricter experimental protocol.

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

Target $\mathcal N(0,\Sigma)$; 5,000 score evaluations, $n = 100$. The metric is the affine-invariant covariance error $\lVert\Sigma^{-1/2}\hat\Sigma\Sigma^{-1/2} - I\rVert_F$, which weighs all principal directions equally (100 iid draws from the target give about 0.24 in 2D). Step size and bandwidth tuned per method and target; median over 10 seeds:

| $\kappa$ (d = 2) | SVGD | SVGD-AdaGrad | SVGD-empirical | Hessian-SVGD | BaM | **BaM-SVGD** |
|---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1    | 0.046 | **0.037** | 0.047 | 0.046 | 0.208 | 0.046 |
| 10   | 0.058 | 0.039 | 0.104 (1/10 div.) | **0.038** | 0.208 | 0.046 |
| 100  | 0.105 | 0.083 | 0.56 (1/10 div.) | 0.252 | 0.208 | **0.046** |
| 1000 | 0.169 | 0.204 | 9.1 (3/10 div.) | 0.200 | 0.208 | **0.046** |

BaM-SVGD's per-seed errors, and its tuned step size and bandwidth (3 and ×4), are the same at every $\kappa$: it needs no re-tuning as the target becomes ill-conditioned. Every other SVGD variant has to change its hyper-parameters with $\kappa$ (vanilla SVGD's step goes from 3 to 0.01) and still loses accuracy: at $\kappa = 1000$ the best of them is 3.7 times less accurate than BaM-SVGD. On well-conditioned targets ($\kappa \le 10$), AdaGrad SVGD and Hessian-SVGD are slightly better. All tuned SVGD variants beat BaM's own iid samples (0.208), because 100 SVGD particles approximate the target better than 100 independent draws. Hessian-SVGD uses the *exact* preconditioner $\Sigma^{-1}$ here, yet loses accuracy at large $\kappa$ because it starts from $\mathcal N(0, I)$, which in its whitened coordinates is very far from the target; BaM-SVGD's advantage comes from the combination of initialisation and metric.

| d ($\kappa$ = 100) | SVGD | SVGD-AdaGrad | SVGD-empirical | Hessian-SVGD | BaM | **BaM-SVGD** | 100 iid draws |
|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 10 | 1.91 | 0.84 | 1.57 (1/10 div.) | 0.60 | 1.01 | **0.35** | 1.05 |
| 50 | 5.20 | 4.68 | 4.08 | **2.14** | 5.04 | 2.49 | 5.05 |

In 50 dimensions, Hessian-SVGD with the exact Hessian is slightly more accurate than BaM-SVGD, which has to estimate its metric from 1,000 score evaluations.

<p align="center"><img src="results/exp1/fig1b_trajectories_kappa1000.png" width="75%"></p>

### Experiment 2: Gaussian mixtures ([`exp2_mixtures.py`](experiments/exp2_mixtures.py))

Both targets are symmetric about the origin, so a method started from $\mathcal N(0, I)$ starts exactly at the centre of symmetry, which favours particle methods on bimodal targets. Every method is therefore run from three starting points $m_0 \in \{(0,0), (2,1), (-3,2)\}$: SVGD's initial particles and BaM's initial Gaussian (also inside BaM-SVGD) are $\mathcal N(m_0, I)$. Step size (0.01 to 300) and bandwidth multiplier (1/32 to 8) are tuned for each target and starting point. Metric: sliced $W_2$ to 5,000 target samples, median over 10 seeds.

**(a) Flat-topped mixture** $\tfrac13\sum_{k\in\{-1,0,1\}}\mathcal N((2k,0), I)$, whose density has a single mode:

| SVGD | SVGD-AdaGrad | BaM | BaM-init-only SVGD | BaM-SVGD |
|:---:|:---:|:---:|:---:|:---:|
| 0.197–0.205 | 0.192–0.196 | 0.431 | 0.193 | **0.190** |

(ranges over the three starting points; BaM-based methods are almost unaffected by the start because BaM converges to the same Gaussian). Paired over all 30 (start, seed) runs, BaM-SVGD minus SVGD is $-0.001 \pm 0.005$: the two are equally accurate.

**(b) Separation sweep**, two components at $(\pm a, 0)$ with unit variance (bimodal for $a > 1$). Number of runs (out of 20, the two off-centre starts pooled) with at least 30% of the particles in each mode:

| $a$ | SVGD | SVGD-AdaGrad | BaM | BaM-SVGD |
|---:|:---:|:---:|:---:|:---:|
| ≤ 1.5 | 20 | 20 | 20 | 20 |
| 2 | 20 | 20 | 0 | 20 |
| 2.5 | 20 | 20 | 0 | 20 |
| 3 | 0 | **20** | 0 | 10 |
| 4 | 0 | **20** | 0 | 0 |

<p align="center"><img src="results/exp2/fig2b_separation_sweep.png" width="100%"></p>

From $a = 2$ on, BaM's fit shrinks to a single component (right panel: its variance approaches $1/(1+a^2)$ of the moment-matched one). BaM-SVGD starts from that fit but its SVGD stage still moves half of the particles to the other mode up to $a = 2.5$, and in half of the runs at $a = 3$; at $a = 4$ it stays in one mode. Vanilla SVGD covers both modes for every $a$ only when it starts exactly at the centre of symmetry (left panel); from the off-centre starts it fails from $a = 3$ on. SVGD with AdaGrad step sizes covers both modes from every start. In this regime the tuned kernels are very narrow (often the smallest bandwidth on the grid), where SVGD behaves increasingly like independent gradient ascent of the particles.

### Experiment 3: Bayesian logistic regression on Covertype ([`exp3_covertype.py`](experiments/exp3_covertype.py))

Posterior over $\beta\in\mathbb R^{55}$ (54 features + intercept, $\mathcal N(0, I)$ prior), 40,000 training rows, 5,000 validation rows (tuning only), 5,000 test rows. Every method gets **35,000 score evaluations** on mini-batches of 200 and returns 100 samples. Ground truth: 4 chains of full-batch HMC (max split-$\hat R$ = 1.007, min ESS = 1,037). Hyper-parameters (step size, bandwidth, $\lambda$, learning rate) tuned on validation log-likelihood; mean ± std over 5 seeds:

| Method | Mean error ↓ | mean \|log(sd / sd_HMC)\| ↓ | mean log(sd / sd_HMC) | Test accuracy | Test log-lik. |
|---|:---:|:---:|:---:|:---:|:---:|
| SVGD | 49.6 ± 9.6 | 1.21 | +1.21 | 0.713 | −0.559 |
| SVGD-AdaGrad | 45.3 ± 2.4 | 0.88 | +0.83 | 0.713 | −0.554 |
| Hessian-SVGD | 39.7 ± 2.5 | 1.29 | +1.28 | 0.740 | −0.537 |
| **BaM-SVGD** | **9.5 ± 1.0** | **0.17** | −0.15 | **0.746** | **−0.531** |
| BaM | 17.9 ± 1.5 | **0.17** | +0.10 | **0.746** | −0.534 |
| ADVI (mean-field) | **9.0 ± 3.1** | 1.04 | −1.03 | **0.745** | **−0.531** |
| 100 iid draws from the HMC moments | 0.75 | 0.06 | 0.00 | 0.747 | −0.530 |

"Mean error" is the Mahalanobis distance $\lVert\Sigma_\text{HMC}^{-1/2}(\hat\mu - \mu_\text{HMC})\rVert$, i.e. measured in posterior standard deviations; the sd columns average over the 55 coordinates (negative = too narrow).

BaM-SVGD is the only method that is accurate in both the mean and the marginal spreads: it is as close to the posterior mean as ADVI, about 4–5 times closer than any other SVGD variant, and its spreads are as accurate as BaM's. Mean-field ADVI matches it on the mean and on predictive metrics but under-disperses by a factor of about $e$; the SVGD variants started from $\mathcal N(0, I)$ remain too wide. With mini-batch gradients, no method gets within a few posterior standard deviations of the posterior mean at this budget (the posterior is very concentrated with $N = 40{,}000$).

<p align="center"><img src="results/exp3/fig3a_posterior_accuracy.png" width="90%"></p>

Bandwidth sensitivity around the tuned settings (test accuracy for bandwidths ×0.1 to ×100 the tuned one): BaM-SVGD 0.742–0.746, Hessian-SVGD 0.721–0.740, SVGD-AdaGrad 0.704–0.713, vanilla SVGD 0.653–0.713. Full tables are in [`results/exp3/log.txt`](results/exp3/log.txt).

---

## What changed from the course report

The original notebooks are kept and reproduced exactly (see below). Re-running the comparisons fairly changed several conclusions:

1. **Kernel width.** The original BaM-SVGD kernel was $\exp(-r^2/2h)$ against $\exp(-r^2/h)$ for vanilla SVGD. All methods now share one kernel and tune its bandwidth.
2. **Step sizes.** The original runs used one fixed step size for all methods. In Experiment 1 this made vanilla SVGD diverge at $\kappa = 1000$; tuned, it converges, but remains 3.7 times less accurate than BaM-SVGD. In Experiment 2 the original advantage of BaM-SVGD on the flat-topped mixture disappears.
3. **Metric.** The original relative Frobenius error $\lVert\hat\Sigma-\Sigma\rVert_F/\lVert\Sigma\rVert_F$ is dominated by the largest eigenvalue and nearly blind to the minor axis at $\kappa = 1000$; the affine-invariant error replaces it (the original metric is still recorded in `results/exp1/metrics.json`).

Also new: AdaGrad and Hessian-preconditioned SVGD baselines, matched budgets in Experiment 3 (originally 20,000 evaluations for SVGD against 35,000 for BaM-SVGD), a validation/test split for tuning, an HMC reference posterior, dimension scaling, the separation sweep with off-centre starts, and 5 instead of 3 seeds on Covertype.

An intermediate version of this re-evaluation tuned step sizes but not bandwidths, started every method at the centre of the symmetric targets, and used grids that capped the step size at 10. That understated BaM-SVGD: its Covertype marginals looked too narrow (mean log sd ratio −0.59, now −0.15) and it appeared to fail on two modes from $a = 2.5$ on. These are the checks worth applying to any such comparison.

## Limitations

- BaM-SVGD inherits the single-Gaussian warm-up; on well-separated modes ($a = 4$ in Experiment 2b) it stays in one mode, and SVGD with AdaGrad step sizes is more robust.
- Tuned values on the edge of their grids: Hessian-SVGD's step size (10, the largest value) at $\kappa \ge 100$ in Experiment 1; in Experiment 2, the smallest bandwidth (1/32) for several methods on well-separated modes and the largest (8) for the BaM-initialised methods on near-Gaussian targets; vanilla SVGD on Covertype (step $10^{-4}$, bandwidth ×8), where a check beyond the grid (steps down to $10^{-5}$, bandwidths up to ×128) found no better validation log-likelihood.
- Hessian-SVGD's Hessian evaluations are not charged to its budget, which favours it.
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

pytest -m "not slow"                             # unit tests (seconds)
pytest                                           # + full reproduction of every reported number (~30 min)
```

Each script writes `log.txt`, `metrics.json` and figures to `results/expN/`.

**Original course-project protocol.** `experiments/original_protocol/` contains the three original experiments unchanged in design (including the factor-2 kernel width and fixed step sizes); `python -m experiments.original_protocol.exp1_anisotropic_gaussian` etc. regenerate `results/original_protocol/`. `tests/test_reproduction.py` checks every number printed in the original Colab notebooks at the precision it was printed with.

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
experiments/                revised experiments (configuration at the top of each file)
experiments/original_protocol/   the course-project experiments, reproduced exactly
results/                    logs, per-seed metrics, figures, cached HMC reference
scripts/download_data.py    data download with checksum
tests/                      unit tests and reproduction tests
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
- Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A., & Rubin, D. B. (2013). *Bayesian Data Analysis*, 3rd ed. (split-$\hat R$, effective sample size).
- Covertype data: Blackard, J. A., & Dean, D. J. (1999), via the LIBSVM data repository (Chang & Lin).

## License

MIT, see [LICENSE](LICENSE).
