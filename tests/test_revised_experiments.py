"""Regression tests for the revised experiments.

Each experiment is re-run into a temporary directory and every number in its
fresh ``metrics.json`` is compared with the committed ``results/expN/metrics.json``,
so the tables and figures in the README are exactly what the code produces.
A relative tolerance of 1e-3 allows for differences in floating-point libraries
across platforms. Experiment 3 needs the Covertype data and reuses the committed
HMC reference so that the test does not re-run HMC.
"""

import importlib
import json
import math
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RTOL = 1e-3
ATOL = 1e-9
SKIP_KEYS = {"elapsed", "elapsed_s", "seconds", "time_s"}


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


def rerun(module_name, result_dir, tmp_path, **kwargs):
    mod = importlib.import_module(f"experiments.{module_name}")
    mod.main(out_override=str(tmp_path), **kwargs)
    fresh = json.loads((tmp_path / "metrics.json").read_text())
    committed = json.loads((ROOT / "results" / result_dir / "metrics.json").read_text())
    assert_close_tree(fresh, committed)


@pytest.mark.slow
def test_experiment1_conditioning(tmp_path):
    rerun("exp1_conditioning", "exp1", tmp_path)


@pytest.mark.slow
def test_experiment2_mixtures(tmp_path):
    rerun("exp2_mixtures", "exp2", tmp_path)


@pytest.mark.slow
def test_experiment3_covertype(tmp_path):
    from experiments._covertype import DEFAULT_DATA

    if not Path(DEFAULT_DATA).exists():
        pytest.skip("Covertype data not downloaded (python scripts/download_data.py)")
    shutil.copy(ROOT / "results" / "exp3" / "hmc_reference.npz", tmp_path / "hmc_reference.npz")
    rerun("exp3_covertype", "exp3", tmp_path)
