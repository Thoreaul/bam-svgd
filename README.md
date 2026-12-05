# BaM-SVGD: Stein Variational Gradient Descent Preconditioned by Batch-and-Match

[![tests](https://github.com/Thoreaul/bam-svgd/actions/workflows/tests.yml/badge.svg)](https://github.com/Thoreaul/bam-svgd/actions/workflows/tests.yml)

Final project for a graduate-level Bayesian statistics course at UC Berkeley.

**Idea.** Stein variational gradient descent (SVGD) is a particle method whose behaviour depends strongly on its kernel: with an isotropic RBF kernel it degrades, and with a constant step size it can diverge, when the posterior is ill-conditioned. Batch-and-Match (BaM) is a score-based Gaussian VI method that fits a full covariance using only gradients of log p and converges exponentially fast on Gaussian targets. BaM-SVGD uses the BaM fit $\mathcal N(\mu^\*, \Sigma^\*)$ twice: to **initialise** the particles and to **precondition** SVGD with the metric $\Sigma^\*$. No Hessians are required.

---

## Method

**Stage 1: BaM warm-up.** Run $T_\text{BaM}$ iterations of BaM (Cai et al., 2024, Algorithm 1) from $\mathcal N(0, I)$. Each iteration draws $B$ samples, evaluates their scores and solves the closed-form proximal update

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

with the Mahalanobis kernel $k(x,y) = \exp\left(-\tfrac{1}{2h}(x-y)^\top(\Sigma^\*)^{-1}(x-y)\right)$ and $h$ set by the median heuristic in the same metric ([`pipeline.py`](src/bamsvgd/pipeline.py)).

**Why it works (whitening).** Let $y = (\Sigma^\*)^{-1/2}x$. Substituting into the update shows that stage 2 is *exactly* vanilla SVGD with an isotropic RBF kernel on the whitened target $\tilde p(y) \propto p\left((\Sigma^\*)^{1/2}y\right)$. For a Gaussian target $\mathcal N(0,\Sigma)$ the whitened target is $\mathcal N(0, M)$ with $M = (\Sigma^\*)^{-1/2}\Sigma(\Sigma^\*)^{-1/2}$, so the conditioning that matters is $\kappa(M)$ rather than $\kappa(\Sigma)$; if $\|M - I\|_\text{op} \le \delta < 1$ then $\kappa(M) \le (1+\delta)/(1-\delta)$. This change of variables is the constant-preconditioner special case of matrix-valued-kernel SVGD (Wang et al., 2019); what BaM adds is a cheap, gradient-only way to obtain a $\Sigma^\*$ for which $\delta$ is small. Both facts are checked numerically in the test suite (`test_whitening_equivalence`, `test_preconditioned_svgd_with_exact_preconditioner_is_affine_invariant`).

---

## Results

All runs use $n = 100$ particles and fixed seeds. Numbers below are produced by the scripts in `experiments/`; full logs, per-seed values (`metrics.json`) and figures are in [`results/`](results).

### Experiment 1: ill-conditioned Gaussians

Target $\mathcal N(0, \Sigma)$ with $\Sigma = R(\pi/6)\,\mathrm{diag}(1, 1/\kappa)\,R(\pi/6)^\top$. Every method gets 5,000 score evaluations. Relative covariance error $\lVert\hat\Sigma - \Sigma\rVert_F / \lVert\Sigma\rVert_F$, median (IQR) over 10 seeds:

| $\kappa$ | SVGD | SVGD + empirical precond. | BaM alone | **BaM-SVGD** |
|---:|:---:|:---:|:---:|:---:|
| 1    | 0.121 (0.048) | 0.107 (0.046) | 0.147 (0.059) | 0.157 (0.037) |
| 10   | 0.225 (0.082) | 0.257 (0.063) | 0.166 (0.077) | **0.120** (0.100) |
| 100  | 0.113 (0.088) | 0.137 (0.050) | 0.160 (0.112) | **0.111** (0.127) |
| 1000 | diverged (10/10) | diverged (10/10) | 0.156 (0.125) | **0.112** (0.128) |

With a constant step size, vanilla SVGD and SVGD preconditioned by its own particle covariance diverge on every seed at $\kappa = 1000$, while BaM-SVGD's error is flat in $\kappa$, consistent with the whitening argument above.

<p align="center"><img src="results/exp1/fig1a_cov_error_vs_kappa.png" width="70%"></p>

### Experiment 2: three-component Gaussian mixture

Target $\tfrac13\sum_{k}\mathcal N\left((2k,0), I\right)$, $k \in \{-1,0,1\}$. At this separation the density is **unimodal** with a flat top (its only local maximum is at the origin), so this experiment tests a strongly non-Gaussian but not yet multimodal target. The ablation *BaM-init-only* shares BaM-SVGD's warm-up and initial particles but runs vanilla SVGD, isolating the effect of the preconditioner. Mean ± std over 10 seeds:

| Method | Sliced $W_2$ to target ↓ | Mode-balance entropy / ln 3 ↑ | Avg. log p ↑ |
|---|:---:|:---:|:---:|
| SVGD | 0.527 ± 0.033 | 0.933 ± 0.015 | −3.211 ± 0.038 |
| BaM alone | 0.450 ± 0.120 | 0.956 ± 0.041 | −3.628 ± 0.410 |
| BaM-init-only SVGD | 0.365 ± 0.110 | 0.967 ± 0.032 | −3.443 ± 0.252 |
| **BaM-SVGD** | **0.266 ± 0.068** | **0.988 ± 0.011** | −3.418 ± 0.123 |

BaM-SVGD has the lowest sliced Wasserstein distance and the most even allocation across components, and it improves on the initialisation-only ablation, so the preconditioner contributes beyond the starting point. Vanilla SVGD has the highest average log-density because it over-concentrates near the central peak (55% of particles in the central component for seed 0).

<p align="center"><img src="results/exp2/fig2c_evolution.png" width="85%"></p>

**Where BaM-SVGD breaks down.** On a two-component mixture with modes at $(\pm 4, 0)$ (a genuinely bimodal target), BaM does not fit a wide Gaussian: on all 5 seeds checked it converges to a single mode, $\mathcal N\left((\pm 4, 0), I\right)$, instead of the moment-matched $\mathcal N\left(0, \mathrm{diag}(17, 1)\right)$. BaM-SVGD starts inside that one mode, and the local SVGD dynamics cannot cross the gap:

| Method (separation 4) | Modes covered (median) | Sliced $W_2$ ↓ |
|---|:---:|:---:|
| **SVGD** | **2 / 2** | **1.242 ± 0.100** |
| BaM alone | 1 / 2 | 3.442 ± 0.063 |
| BaM-init-only SVGD | 1 / 2 | 3.463 ± 0.038 |
| BaM-SVGD | 1 / 2 | 3.455 ± 0.031 |

So BaM-SVGD is only as good as its warm-up: it helps when the BaM Gaussian covers the posterior mass (separation 2 above) and fails when BaM collapses onto one mode. Only these two separations were run; the location of the transition between them was not mapped.

<p align="center"><img src="results/exp2/fig2d_failure_case.png" width="85%"></p>

### Experiment 3: Bayesian logistic regression on Covertype

Posterior over $\beta \in \mathbb R^{55}$ (54 features + intercept, $\mathcal N(0, I)$ prior), $N = 40{,}000$ training / $10{,}000$ test rows, mini-batches of 200. MAP test accuracy (scikit-learn): 0.7509.

**(a) Kernel-bandwidth sensitivity**, test accuracy (mean ± std over 3 seeds) as the median-heuristic bandwidth is multiplied by $c$:

| $c$ | 0.1 | 1 | 10 | 100 |
|---|:---:|:---:|:---:|:---:|
| SVGD | 0.682 ± 0.006 | 0.691 ± 0.002 | 0.584 ± 0.007 | 0.583 ± 0.014 |
| **BaM-SVGD** | **0.746 ± 0.002** | **0.748 ± 0.002** | **0.744 ± 0.005** | **0.743 ± 0.006** |

Across three orders of magnitude of bandwidth, BaM-SVGD's accuracy varies by 0.006 and its test log-likelihood by 0.018; vanilla SVGD's vary by 0.108 and 3.23.

**(b) Warm-up robustness** at a matched budget of 15,000 score evaluations: BaM reaches 0.741–0.746 accuracy for $\lambda \in [5, 50]$ and degrades for $\lambda \le 1$; ADVI with Adam reaches 0.750 at its best learning rate ($10^{-2}$) and 0.712–0.728 at $10^{-3}$ and $10^{-1}$. On this problem both warm-ups are robust within a working range, so the case for BaM rests on needing no learning rate or optimiser state rather than on accuracy.

<p align="center"><img src="results/exp3/fig3a_bandwidth_sensitivity.png" width="85%"></p>

---

## Limitations

These are stated so that the results are read at their actual strength.

- **Kernel conventions differ by a factor of 2.** The Euclidean kernel is $\exp(-r^2/h)$ and the Mahalanobis kernel is $\exp(-r^2/2h)$, both with the same median-heuristic $h$. After whitening, BaM-SVGD therefore uses twice the bandwidth of vanilla SVGD at the same multiplier. This is kept to reproduce the original experiments and is documented in [`kernels.py`](src/bamsvgd/kernels.py).
- **Baselines use plain SGD.** SVGD is run with a constant step size and no AdaGrad, to expose the effect of the kernel itself. In Experiment 3 the budgets are not matched: vanilla SVGD uses 20,000 score evaluations and BaM-SVGD 35,000 (15,000 for BaM + 20,000 for SVGD).
- **BaM on a non-Gaussian target does not converge to the moment-matched Gaussian.** On the Experiment 2 mixture, BaM's covariance after 100 iterations is $\mathrm{diag}(5.19, 1.00)$ versus the moment-matched $\mathrm{diag}(3.67, 1)$ (relative error 0.40).
- **Multimodality.** BaM-SVGD inherits BaM's single-Gaussian warm-up and fails when BaM collapses onto one mode (Experiment 2, separation 4).
- **Small scale.** Experiments 1 and 2 are two-dimensional; Experiment 3 uses 3 seeds.
- **Missing comparison.** Matrix-valued-kernel SVGD with a Hessian-based constant preconditioner (Wang et al., 2019) is the closest prior method and is not yet included as a baseline.

---

## Reproducing the results

Requires Python ≥ 3.10.

```bash
git clone https://github.com/Thoreaul/bam-svgd.git
cd bam-svgd
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .

python experiments/exp1_anisotropic_gaussian.py   # ~5 s
python experiments/exp2_gaussian_mixture.py       # ~5 s
python scripts/download_data.py                   # Covertype, 8 MB, SHA-256 checked
python experiments/exp3_blr_covertype.py          # ~30 s
```

Each script writes `log.txt`, `metrics.json` and its figures to `results/expN/`.

```bash
pytest                 # unit tests + reproduction of every reported number (~35 s)
```

`requirements.txt` pins the exact versions the results were generated with (Python 3.13, NumPy 2.5, SciPy 1.18, scikit-learn 1.9).

## Repository layout

```
src/bamsvgd/          the library
  bam.py              Batch-and-Match (closed-form proximal updates)
  kernels.py          RBF / Mahalanobis kernels, median heuristic, SVGD direction
  svgd.py             vanilla, preconditioned and empirically-preconditioned SVGD
  pipeline.py         BaM-SVGD (warm-up + preconditioned SVGD)
  advi.py             mean-field ADVI baseline (Adam)
  targets.py          score functions: Gaussian, Gaussian mixture, Bayesian logistic regression
  metrics.py          covariance error, Gaussian W2, sliced W2, mode metrics, predictive metrics
experiments/          one script per experiment (configuration at the top of each file)
results/              logs, per-seed metrics and figures produced by the scripts
scripts/              data download
tests/                unit tests and end-to-end reproduction tests
```

## Implementation notes

- **Determinism.** All randomness comes from explicitly seeded `numpy.random.Generator` objects passed into the library functions; the library has no global random state. Seed offsets follow the original notebooks so that their outputs are reproduced exactly.
- **Numerical safeguards.** Covariances are symmetrised after every BaM step; small ridges ($10^{-8}$ to $10^{-6}$, listed at the top of each experiment script) are added before Cholesky factorisations and inversions. Pairwise Mahalanobis distances use the factorisation $x_i^\top A x_i + x_j^\top A x_j - 2x_i^\top A x_j$ (two $n \times d$ by $d \times d$ products instead of an $O(n^2 d^2)$ `einsum`), verified against the direct formula in the tests.
- **Divergence handling.** In Experiment 1, a run whose particles become non-finite or whose covariance becomes singular is recorded as diverged rather than silently dropped, and divergence rates are reported.

## References

- Cai, D., Modi, C., Pillaud-Vivien, L., Margossian, C. C., Gower, R. M., Blei, D. M., & Saul, L. K. (2024). Batch and match: black-box variational inference with a score-based divergence. *ICML*.
- Liu, Q., & Wang, D. (2016). Stein variational gradient descent: a general purpose Bayesian inference algorithm. *NeurIPS*.
- Wang, D., Tang, Z., Bajaj, C., & Liu, Q. (2019). Stein variational gradient descent with matrix-valued kernels. *NeurIPS*.
- Kucukelbir, A., Tran, D., Ranganath, R., Gelman, A., & Blei, D. M. (2017). Automatic differentiation variational inference. *JMLR*.
- Covertype data: Blackard, J. A., & Dean, D. J. (1999), via the LIBSVM data repository (Chang & Lin).

## License

MIT, see [LICENSE](LICENSE).
