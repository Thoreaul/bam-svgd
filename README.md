# BaM-SVGD: Stein Variational Gradient Descent Preconditioned by Batch-and-Match

[![tests](https://github.com/Thoreaul/bam-svgd/actions/workflows/tests.yml/badge.svg)](https://github.com/Thoreaul/bam-svgd/actions/workflows/tests.yml)

Final project for a graduate-level Bayesian statistics course at UC Berkeley, re-implemented as a tested Python package and re-evaluated under a stricter experimental protocol.

**Idea.** Stein variational gradient descent (SVGD) is a particle method whose behaviour depends on its kernel and step size, both of which are hard to set when the posterior is ill-conditioned. Batch-and-Match (BaM) is a score-based Gaussian VI method that fits a full covariance using only gradients of log p and converges exponentially fast on Gaussian targets. BaM-SVGD uses the BaM fit $\mathcal N(\mu^\*, \Sigma^\*)$ twice: to **initialise** the particles and to **precondition** SVGD with the metric $\Sigma^\*$. No Hessians are needed.

**Findings in brief** (revised protocol, every baseline's step size tuned):

- **Conditioning.** BaM-SVGD's error is *identical* for condition numbers from 1 to 1000 (an empirical confirmation of its affine invariance), whereas vanilla SVGD's error at a fixed budget grows by a factor of 70. A well-tuned AdaGrad SVGD is better than BaM-SVGD up to $\kappa = 100$ but degrades at $\kappa = 1000$; in 10 and 50 dimensions BaM-SVGD is the most accurate method tested.
- **Multimodality is a limitation.** On a flat-topped mixture, tuned vanilla SVGD is as good as or better than BaM-SVGD; once the modes are separated (half-distance ≥ 2 standard deviations) BaM fits a single component and BaM-SVGD inherits the failure.
- **Real data.** On Bayesian logistic regression (Covertype, $d = 55$) with a matched budget of mini-batch gradients, BaM-SVGD ties the best Gaussian methods on predictive metrics and is about 5 times closer to the HMC posterior mean than any SVGD variant, but its marginal spreads are too narrow (by a factor of about 1.8), whereas BaM alone gets them nearly right.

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

- **One implementation, one kernel convention.** Every SVGD variant runs through the same function with kernel $\exp(-r^2/h)$ in its own metric and the median-heuristic bandwidth.
- **Every hyper-parameter is tuned for every method**, separately for each target, on a grid, using seeds (or, on real data, a validation set) disjoint from those used for reporting. A tuned value never sits at the edge of its grid except where noted.
- **Matched budgets** in score (gradient) evaluations.
- **Baselines.** Vanilla SVGD; SVGD with the AdaGrad-style step adaptation of Liu & Wang's reference code; SVGD preconditioned by the particles' own covariance; matrix-kernel SVGD with the averaged Hessian as preconditioner (Wang et al., 2019); BaM alone; mean-field ADVI.

## Results

### Experiment 1: ill-conditioned Gaussians ([`exp1_conditioning.py`](experiments/exp1_conditioning.py))

Target $\mathcal N(0,\Sigma)$; 5,000 score evaluations, $n = 100$. The metric is the affine-invariant covariance error $\lVert\Sigma^{-1/2}\hat\Sigma\Sigma^{-1/2} - I\rVert_F$, which weighs all principal directions equally (100 iid draws from the target give about 0.24 in 2D). Median over 10 seeds:

| $\kappa$ (d = 2) | SVGD | SVGD-AdaGrad | SVGD-empirical | Hessian-SVGD | BaM | **BaM-SVGD** |
|---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1    | 0.128 | 0.124 | 0.129 | 0.128 | 0.208 | 0.143 |
| 10   | **0.078** | 0.116 | 0.104 (1/10 div.) | 0.122 | 0.208 | 0.143 |
| 100  | 0.77 | **0.083** | 4.2 (3/10 div.) | 0.73 | 0.208 | 0.143 |
| 1000 | 9.4 | 0.48 | 46 (3/10 div.) | 11.6 | 0.208 | **0.143** |

BaM-SVGD's per-seed errors are the same at every $\kappa$, and it beats BaM's own iid samples (0.208): the SVGD stage reduces Monte Carlo error. Vanilla SVGD needs its step size cut from 3 to 0.003 as $\kappa$ grows and still does not converge within the budget. Hessian-SVGD uses the *exact* preconditioner here, yet fails at large $\kappa$ because it starts from $\mathcal N(0, I)$, which in its whitened coordinates is very far from the target; BaM-SVGD's advantage comes from the combination of initialisation and metric.

| d ($\kappa$ = 100) | SVGD | SVGD-AdaGrad | SVGD-empirical | Hessian-SVGD | BaM | **BaM-SVGD** | 100 iid draws |
|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 10 | 3.05 | 1.75 | 2.62 | 1.82 | 1.01 | **0.93** | 1.05 |
| 50 | 5.20 | 5.82 | 7.44 | 6.39 | 5.04 | **4.16** | 5.05 |

<p align="center"><img src="results/exp1/fig1b_trajectories_kappa1000.png" width="75%"></p>

### Experiment 2: Gaussian mixtures ([`exp2_mixtures.py`](experiments/exp2_mixtures.py))

**(a) Flat-topped mixture** $\tfrac13\sum_{k\in\{-1,0,1\}}\mathcal N((2k,0), I)$. Its density has a single mode, so this is a non-Gaussian but unimodal target. Sliced $W_2$ to the target, mean ± std over 10 seeds:

| SVGD | SVGD-AdaGrad | BaM | BaM-init-only SVGD | BaM-SVGD |
|:---:|:---:|:---:|:---:|:---:|
| **0.205 ± 0.003** | **0.204 ± 0.004** | 0.450 ± 0.120 | 0.215 ± 0.019 | 0.232 ± 0.047 |

With a tuned step size, vanilla SVGD is at least as accurate as BaM-SVGD here; the ablation that keeps BaM's initialisation but drops its metric is also no worse.

**(b) Separation sweep**, two components at $(\pm a, 0)$ with unit variance (bimodal for $a > 1$):

<p align="center"><img src="results/exp2/fig2b_separation_sweep.png" width="90%"></p>

Up to $a = 1.5$ BaM fits a wide Gaussian and all SVGD-based methods are equally accurate. From $a = 2$ on, BaM's fit shrinks towards a single component (right panel, approaching $1/(1+a^2)$ of the moment-matched variance), and BaM-SVGD, initialised and preconditioned by that fit, stays trapped in one mode, while vanilla SVGD from $\mathcal N(0, I)$ covers both.

### Experiment 3: Bayesian logistic regression on Covertype ([`exp3_covertype.py`](experiments/exp3_covertype.py))

Posterior over $\beta\in\mathbb R^{55}$ (54 features + intercept, $\mathcal N(0, I)$ prior), 40,000 training rows, 5,000 validation rows (tuning only), 5,000 test rows. Every method gets **35,000 score evaluations** on mini-batches of 200 and returns 100 samples. Ground truth: 4 chains of full-batch HMC (max split-$\hat R$ = 1.007, min ESS = 1,037). Mean ± std over 5 seeds:

| Method | Mean error ↓ | mean \|log(sd / sd_HMC)\| ↓ | mean log(sd / sd_HMC) | Test accuracy | Test log-lik. |
|---|:---:|:---:|:---:|:---:|:---:|
| SVGD | 49.1 ± 1.7 | 0.85 | +0.84 | 0.711 | −0.566 |
| SVGD-AdaGrad | 45.1 ± 2.5 | 0.52 | +0.26 | 0.713 | −0.555 |
| Hessian-SVGD | 57.6 ± 10.4 | 1.01 | +0.82 | 0.740 | −0.541 |
| **BaM-SVGD** | **9.5 ± 1.0** | 0.59 | −0.59 | **0.745** | **−0.531** |
| BaM | 17.9 ± 1.5 | **0.17** | +0.10 | **0.746** | −0.534 |
| ADVI (mean-field) | **9.0 ± 3.1** | 1.04 | −1.03 | **0.745** | **−0.531** |
| 100 iid draws from the HMC moments | 0.75 | 0.06 | 0.00 | 0.747 | −0.530 |

"Mean error" is the Mahalanobis distance $\lVert\Sigma_\text{HMC}^{-1/2}(\hat\mu - \mu_\text{HMC})\rVert$, i.e. measured in posterior standard deviations; the sd columns average over the 55 coordinates (negative = too narrow).

With mini-batch gradients no method gets within a few posterior standard deviations of the posterior mean at this budget (the posterior is very concentrated with $N = 40{,}000$). BaM-SVGD and ADVI are closest, about 5 times closer than any SVGD variant. BaM alone has by far the most accurate marginal spreads. The SVGD stage of BaM-SVGD shrinks them by a factor of about 1.8, and mean-field ADVI by about $e$, while the SVGD variants started from $\mathcal N(0, I)$ remain too wide.

<p align="center"><img src="results/exp3/fig3a_posterior_accuracy.png" width="90%"></p>

Bandwidth sensitivity at the tuned settings (test accuracy across $h/h_\text{med} \in \{0.1, 1, 10, 100\}$): BaM-SVGD 0.731–0.745, Hessian-SVGD 0.719–0.742, vanilla SVGD 0.643–0.711. Full tables are in [`results/exp3/log.txt`](results/exp3/log.txt).

---

## What changed from the course report

The original notebooks are kept and reproduced exactly (see below). Re-running them under the protocol above changed three conclusions:

1. **Kernel width.** The original BaM-SVGD kernel was $\exp(-r^2/2h)$ against $\exp(-r^2/h)$ for vanilla SVGD, a factor-2 confound. Both now use $\exp(-r^2/h)$.
2. **Step sizes.** The original runs used one fixed step size for all methods. In Experiment 1 this made vanilla SVGD diverge at $\kappa = 1000$; with a tuned step it converges, though slowly. In Experiment 2 it left vanilla SVGD unconverged; tuned, vanilla SVGD matches or beats BaM-SVGD on the flat-topped mixture.
3. **Metric.** The original relative Frobenius error $\lVert\hat\Sigma-\Sigma\rVert_F/\lVert\Sigma\rVert_F$ is dominated by the largest eigenvalue and nearly blind to the minor axis at $\kappa = 1000$; the affine-invariant error replaces it (the original metric is still recorded in `results/exp1/metrics.json`).

Also new: AdaGrad and Hessian-preconditioned SVGD baselines, matched budgets in Experiment 3 (originally 20,000 evaluations for SVGD against 35,000 for BaM-SVGD), a validation/test split for tuning, an HMC reference posterior, dimension scaling, the separation sweep, and 5 instead of 3 seeds on Covertype.

## Limitations

- BaM-SVGD inherits the single-Gaussian warm-up and fails on well-separated modes (Experiment 2b).
- With 100 particles in 55 dimensions, its SVGD stage makes the marginals too narrow, undoing BaM's accurate spreads (Experiment 3).
- Hessian-SVGD's Hessian evaluations are not charged to its budget, which favours it. On the $d = 10$ target its tuned step (10) is at the edge of the grid; the next value (30) was unstable.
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

python -m experiments.exp1_conditioning          # ~2 min
python -m experiments.exp2_mixtures              # ~1 min
python -m experiments.exp3_covertype             # ~1 min (+4 min for HMC if the cached reference is removed)

pytest                                           # unit tests + both reproduction suites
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
