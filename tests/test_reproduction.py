"""End-to-end reproduction tests for the original course-project protocol.

Re-run each experiment and check every number reported in the original
notebooks (``reference_values.json``) at the precision it was printed with.
Experiments 1 and 2 take a few seconds; Experiment 3 needs the Covertype data
(``python scripts/download_data.py``), takes about 30 seconds, and is skipped
when the data are absent.
"""

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REF = json.loads((ROOT / "tests" / "reference_values.json").read_text())


def check(actual, printed, decimals, label):
    """``actual`` must round to the value the notebook printed with ``decimals`` decimals."""
    tol = 0.5 * 10.0 ** (-decimals) + 1e-12
    assert abs(actual - printed) <= tol, (
        f"{label}: got {actual!r}, original notebook printed {printed!r}"
    )


def run(module_name, tmp_path, *args):
    mod = importlib.import_module(f"experiments.original_protocol.{module_name}")
    mod.main(*args, str(tmp_path)) if args else mod.main(str(tmp_path))
    return json.loads((tmp_path / "metrics.json").read_text())


@pytest.mark.slow
def test_experiment1(tmp_path):
    m = run("exp1_anisotropic_gaussian", tmp_path)
    ref = REF["exp1"]
    for name, (c, me, r) in ref["smoke_test_kappa100_seed0"].items():
        got = m["smoke_test_kappa100_seed0"][name]
        check(got["cov_rel_err"], c, 3, f"smoke {name} cov_err")
        check(got["mean_err"], me, 3, f"smoke {name} mean_err")
        check(got["minor_sd_ratio"], r, 3, f"smoke {name} minor_sd")
    for key, val in ref["sweep_cov_err_median"].items():
        kappa, name = key.split("/")
        row = m["sweep"][f"kappa={kappa}/{name}"]
        if val is None:
            assert row["diverged_fraction"] == 1.0, key
        else:
            assert row["diverged_fraction"] == 0.0, key
            check(row["cov_rel_err_median"], val, 3, f"sweep {key}")
    for key, val in ref["sweep_minor_sd_ratio_median"].items():
        kappa, name = key.split("/")
        check(
            m["sweep"][f"kappa={kappa}/{name}"]["minor_sd_ratio_median"], val, 3, f"minor_sd {key}"
        )
    for kappa, (target, van, emp, bam) in ref["h3"].items():
        row = m["h3_grads_to_target"][f"kappa={kappa}"]
        check(row["target"], target, 4, f"H3 target kappa={kappa}")
        assert [row["SVGD-vanilla"], row["SVGD-empirical-precond"], row["BaM-alone"]] == [
            van,
            emp,
            bam,
        ]


@pytest.mark.slow
def test_experiment2(tmp_path):
    m = run("exp2_gaussian_mixture", tmp_path)
    ref = REF["exp2"]
    check(m["bam_fit_seed0"]["rel_err_vs_moment_matched"], ref["bam_fit_rel_err"], 4, "BaM fit")
    for name, (ent, w2, ll) in ref["smoke_test_seed0"].items():
        got = m["smoke_test_seed0"][name]
        check(got["mode_entropy"], ent, 3, f"smoke {name} entropy")
        check(got["sliced_w2"], w2, 3, f"smoke {name} sliced_w2")
        check(got["avg_log_lik"], ll, 3, f"smoke {name} log-lik")
    keys = [
        "entropy_normalised_mean",
        "entropy_normalised_std",
        "sliced_w2_mean",
        "sliced_w2_std",
        "avg_log_lik_mean",
        "avg_log_lik_std",
    ]
    for name, vals in ref["full"].items():
        assert m["full"][name]["mode_coverage"] == [3] * 10
        for k, v in zip(keys, vals):
            check(m["full"][name][k], v, 3, f"{name} {k}")
    for name, (cov, w2, sd) in ref["failure_case_sep4"].items():
        got = m["failure_case_sep4"]["methods"][name]
        assert int(np.median(got["mode_coverage"])) == cov, name
        check(got["sliced_w2_mean"], w2, 3, f"sep4 {name} sliced_w2")
        check(got["sliced_w2_std"], sd, 3, f"sep4 {name} sliced_w2 std")


@pytest.mark.slow
def test_experiment3(tmp_path):
    data = ROOT / "data" / "covtype.libsvm.binary.scale.bz2"
    if not data.exists():
        pytest.skip("Covertype data not downloaded (python scripts/download_data.py)")
    m = run("exp3_blr_covertype", tmp_path, str(data))
    ref = REF["exp3"]
    check(m["map"]["test_accuracy"], ref["map_accuracy"], 4, "MAP accuracy")
    for name, (acc, ll) in ref["smoke_test_seed0"].items():
        check(m["smoke_test_seed0"][name]["accuracy"], acc, 4, f"smoke {name} acc")
        check(m["smoke_test_seed0"][name]["log_lik"], ll, 4, f"smoke {name} ll")
    for name, cos in ref["cosine_vs_map"].items():
        check(m["smoke_test_seed0"][name]["cos_mean_vs_map"], cos, 4, f"cos {name}")
    for mult, rows in ref["part_a"].items():
        for name, (acc, sd, ll) in rows.items():
            got = m["part_a_bandwidth"][name][mult]
            check(np.mean(got["acc"]), acc, 4, f"(a) {name} {mult} acc")
            check(np.std(got["acc"]), sd, 4, f"(a) {name} {mult} sd")
            check(np.mean(got["log_lik"]), ll, 3, f"(a) {name} {mult} ll")
    for method, rows in ref["part_b"].items():
        for label, (acc, sd, ll) in rows.items():
            got = m["part_b_warmup"][method][label]
            check(np.mean(got["acc"]), acc, 4, f"(b) {method} {label} acc")
            check(np.std(got["acc"]), sd, 4, f"(b) {method} {label} sd")
            check(np.mean(got["log_lik"]), ll, 3, f"(b) {method} {label} ll")
