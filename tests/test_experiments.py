"""Regression tests for the reported experiment results.

Two kinds of check, chosen by how reproducible each experiment is across machines:

* Experiment 3 is numerically stable: re-run, every number in the fresh
  ``metrics.json`` must match the committed ``results/exp3/metrics.json`` to a
  relative tolerance of 1e-3. It needs the Covertype data and reuses the
  committed HMC reference so that the test does not re-run HMC.

* Experiments 1 and 2 contain settings at the edge of numerical stability
  (e.g. Hessian-SVGD with its largest step size, or step 30 with a bandwidth of
  1/32 on well-separated modes). There, the last bits of floating-point
  arithmetic, which differ between CPUs and BLAS builds, can change individual
  runs, so exact values are only reproducible on the machine that produced
  them. For these experiments the tests check the conclusions stated in the
  README instead: once on the committed results (fast) and once on a fresh
  re-run (slow).
"""

import importlib
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RTOL = 1e-3
ATOL = 1e-9
SKIP_KEYS = {"elapsed", "elapsed_s", "seconds", "time_s"}
BALANCED = 0.3  # a run covers both modes if each holds at least this fraction of particles
OFF_CENTRE = ["(2,1)", "(-3,2)"]


def committed(result_dir):
    return json.loads((ROOT / "results" / result_dir / "metrics.json").read_text())


def rerun(module_name, tmp_path, **kwargs):
    mod = importlib.import_module(f"experiments.{module_name}")
    mod.main(out_override=str(tmp_path), **kwargs)
    return json.loads((tmp_path / "metrics.json").read_text())


# ---------------------------------------------------------------------------
# Experiment 1: conclusions
# ---------------------------------------------------------------------------
def _median(r):
    return r["whitened_err_median"]


def check_experiment1(m):
    sweep = m["kappa_sweep_d2"]
    kappas = ["kappa=1", "kappa=10", "kappa=100", "kappa=1000"]
    bam_svgd = [sweep[k]["BaM-SVGD"] for k in kappas]

    # Affine invariance: identical per-seed errors and tuned settings at every kappa.
    for r in bam_svgd[1:]:
        np.testing.assert_allclose(
            r["whitened_err_per_seed"], bam_svgd[0]["whitened_err_per_seed"], rtol=1e-6
        )
        assert (r["step"], r["bandwidth_mult"]) == (
            bam_svgd[0]["step"],
            bam_svgd[0]["bandwidth_mult"],
        )
    assert bam_svgd[0]["diverged"] == 0

    # At kappa = 1000 every other SVGD variant is at least 3 times less accurate.
    k1000 = sweep["kappa=1000"]
    others = [r for name, r in k1000.items() if name not in ("BaM-SVGD", "BaM")]
    assert min(_median(r) for r in others) >= 3.0 * _median(k1000["BaM-SVGD"])

    # On well-conditioned targets AdaGrad or Hessian-SVGD is slightly better.
    for k in ("kappa=1", "kappa=10"):
        best = min(_median(sweep[k]["SVGD-AdaGrad"]), _median(sweep[k]["Hessian-SVGD"]))
        assert best < _median(sweep[k]["BaM-SVGD"]), k

    # All tuned SVGD variants beat BaM's own iid samples on well-conditioned targets.
    assert _median(sweep["kappa=1"]["BaM-SVGD"]) < _median(sweep["kappa=1"]["BaM"])

    # Dimension: BaM-SVGD is the most accurate at d = 10; at d = 50 only
    # Hessian-SVGD (with the exact Hessian) is better.
    dims = m["dimension_sweep_kappa100"]
    d10, d50 = dims["d=10"], dims["d=50"]
    assert _median(d10["BaM-SVGD"]) == min(_median(r) for r in d10.values())
    better_at_50 = [n for n, r in d50.items() if _median(r) < _median(d50["BaM-SVGD"])]
    assert better_at_50 == ["Hessian-SVGD"]


# ---------------------------------------------------------------------------
# Experiment 2: conclusions
# ---------------------------------------------------------------------------
def covered(sweep, a, method, starts):
    """Number of runs, pooled over ``starts``, with both modes covered."""
    fr = np.concatenate(
        [
            [
                np.nan if x is None else x
                for x in sweep[f"a={a:g}"][s][method]["min_component_fraction_per_seed"]
            ]
            for s in starts
        ]
    )
    return int(np.sum(fr >= BALANCED)), len(fr)


def check_experiment2(m):
    # (a) Flat-topped mixture: BaM-SVGD and vanilla SVGD are equally accurate.
    paired = m["flat_top_three_components"]["bam_svgd_minus_svgd"]
    assert abs(paired["mean_difference"]) <= 2.0 * paired["standard_error"] + 0.005

    sweep = m["separation_sweep"]
    particle = ["SVGD", "SVGD-AdaGrad", "BaM-init-only-SVGD", "BaM-SVGD"]

    # Up to a = 1.5 every particle method covers both modes in every run.
    for a in (0.5, 1.0, 1.5):
        for meth in particle:
            n, tot = covered(sweep, a, meth, ["(0,0)", *OFF_CENTRE])
            assert n == tot, (a, meth, n)

    # From a = 2 on, BaM alone fits one component.
    for a in (2.0, 2.5, 3.0, 4.0):
        assert covered(sweep, a, "BaM", OFF_CENTRE)[0] == 0, a

    # From the centre of symmetry vanilla SVGD covers both modes at every a.
    for a in (2.0, 2.5, 3.0, 4.0):
        n, tot = covered(sweep, a, "SVGD", ["(0,0)"])
        assert n == tot, (a, n)

    # Off-centre starts.
    for a in (2.0, 2.5):
        assert covered(sweep, a, "BaM-SVGD", OFF_CENTRE)[0] >= 18, a
    for a in (2.0, 2.5, 3.0, 4.0):
        assert covered(sweep, a, "SVGD-AdaGrad", OFF_CENTRE)[0] >= 15, a
    for a in (3.0, 4.0):
        assert covered(sweep, a, "SVGD", OFF_CENTRE)[0] <= 2, a
    n_bam_svgd, _ = covered(sweep, 3.0, "BaM-SVGD", OFF_CENTRE)
    assert 5 <= n_bam_svgd <= 15  # about half of the runs at a = 3 ...
    assert n_bam_svgd > covered(sweep, 3.0, "SVGD", OFF_CENTRE)[0]  # ... where vanilla SVGD fails
    assert covered(sweep, 4.0, "BaM-SVGD", OFF_CENTRE)[0] <= 2  # and BaM-SVGD fails at a = 4


# ---------------------------------------------------------------------------
# Experiment 3: exact values
# ---------------------------------------------------------------------------
def assert_close_tree(actual, expected, path="metrics"):
    if isinstance(expected, dict):
        assert isinstance(actual, dict), path
        assert set(actual) == set(expected), f"{path}: keys differ"
        for k in expected:
            if k in SKIP_KEYS:
                continue
            assert_close_tree(actual[k], expected[k], f"{path}/{k}")
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), path
        for i, (a, e) in enumerate(zip(actual, expected)):
            assert_close_tree(a, e, f"{path}[{i}]")
    elif isinstance(expected, bool) or expected is None or isinstance(expected, str):
        assert actual == expected, f"{path}: got {actual!r}, committed {expected!r}"
    elif isinstance(expected, (int, float)):
        assert isinstance(actual, (int, float)), path
        if math.isinf(expected):
            assert actual == expected, path
        else:
            assert math.isclose(actual, expected, rel_tol=RTOL, abs_tol=ATOL), (
                f"{path}: got {actual!r}, committed {expected!r}"
            )
    else:  # pragma: no cover
        raise TypeError(f"{path}: unexpected type {type(expected)}")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_committed_experiment1_supports_readme():
    check_experiment1(committed("exp1"))


def test_committed_experiment2_supports_readme():
    check_experiment2(committed("exp2"))


@pytest.mark.slow
def test_experiment1_rerun_supports_readme(tmp_path):
    check_experiment1(rerun("exp1_conditioning", tmp_path))


@pytest.mark.slow
def test_experiment2_rerun_supports_readme(tmp_path):
    check_experiment2(rerun("exp2_mixtures", tmp_path))


@pytest.mark.slow
def test_experiment3_reproduces_exactly(tmp_path):
    from experiments._covertype import DEFAULT_DATA

    if not Path(DEFAULT_DATA).exists():
        pytest.skip("Covertype data not downloaded (python scripts/download_data.py)")
    shutil.copy(ROOT / "results" / "exp3" / "hmc_reference.npz", tmp_path / "hmc_reference.npz")
    assert_close_tree(rerun("exp3_covertype", tmp_path), committed("exp3"))
