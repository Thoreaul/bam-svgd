"""BaM-SVGD: Stein variational gradient descent preconditioned by Batch-and-Match VI.

Public API
----------
- :func:`run_bam` / :func:`bam_step` — Batch-and-Match Gaussian VI (Cai et al., 2024).
- :func:`run_svgd` — vanilla SVGD with an RBF kernel (Liu & Wang, 2016).
- :func:`run_preconditioned_svgd` — SVGD with a constant preconditioner and
  Mahalanobis kernel.
- :func:`bam_svgd` — the full two-stage method: BaM warm-up, then SVGD
  initialised from and preconditioned by the BaM Gaussian.
- :func:`run_advi` — mean-field ADVI baseline.
"""

from .advi import ADVIResult, run_advi
from .bam import BaMResult, bam_step, run_bam
from .pipeline import BaMSVGDResult, bam_svgd
from .svgd import run_empirical_precond_svgd, run_preconditioned_svgd, run_svgd

__version__ = "1.0.0"

__all__ = [
    "ADVIResult",
    "BaMResult",
    "BaMSVGDResult",
    "bam_step",
    "bam_svgd",
    "run_advi",
    "run_bam",
    "run_empirical_precond_svgd",
    "run_preconditioned_svgd",
    "run_svgd",
]
