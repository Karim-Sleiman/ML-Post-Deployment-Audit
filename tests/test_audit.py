"""Tests for run_audit.py.

    python tests/test_audit.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scipy.stats import ks_2samp  # noqa: E402

from run_audit import delta_noise, ecdf_diff_stats, oracle_threshold, run_seed  # noqa: E402
from umbrella import REF_ALPHA, REF_DELTA, error_rates  # noqa: E402


def test_ecdf_diff_stats():
    rng = np.random.default_rng(2)
    for _ in range(20):
        p, q = rng.random(rng.integers(5, 120)), rng.random(rng.integers(5, 120)) ** rng.uniform(0.5, 2)
        two, plus = ecdf_diff_stats(p, q)
        assert abs(two - ks_2samp(p, q).statistic) < 1e-12
        assert 0 <= plus <= two + 1e-12
    # site (q) scores higher -> F_P > F_Q -> large Delta_plus; lower -> Delta_plus about 0
    p = rng.random(200)
    assert ecdf_diff_stats(p, p + 0.3)[1] > 0.25
    assert ecdf_diff_stats(p, p - 0.3)[1] < 0.02


def test_delta_noise_baseline():
    nb = delta_noise(84, 155, n_sims=2000)
    assert 0 < nb["delta_plus_noise_mean"] < nb["delta_noise_mean"] < nb["delta_noise_p95"]
    assert nb["delta_plus_noise_mean"] < nb["delta_plus_noise_p95"] <= nb["delta_noise_p95"] + 1e-12


def test_oracle_threshold_is_most_permissive_valid_t():
    rng = np.random.default_rng(1)
    for m in (10, 31, 100):
        b = rng.random(m)
        for alpha in (0.05, 0.1, 0.2):
            t = oracle_threshold(b, alpha)
            assert np.mean(b > t) <= alpha + 1e-12
            # any smaller data value would let one more bad mask through and break alpha
            smaller = np.sort(b)[np.sort(b) < t]
            if len(smaller):
                assert np.mean(b > smaller[-1]) > alpha
    assert oracle_threshold(np.array([0.3, 0.7]), 1.0) == -math.inf
    assert math.isnan(oracle_threshold(np.array([]), 0.1))


def test_seed0_matches_step4_single_split():
    """run_seed(0) must reproduce umbrella.py --review (same split, model and thresholds)."""
    step4 = ROOT / "outputs" / "umbrella" / "errors.csv"
    if not step4.exists():
        print("  (skipped: outputs/umbrella/errors.csv missing)")
        return
    from scorer import load_data

    df, _ = load_data()
    ours, _ = run_seed(0, df)
    ref = pd.read_csv(step4).rename(columns={"Rule": "rule", "Method": "method", "Site": "site"})
    m = ours.merge(ref, on=["rule", "alpha", "delta", "method", "site"], suffixes=("", "_ref"))
    assert len(m) == len(ref) == 3 * 3 * 2 * 3 * 4
    for col in ("type1", "type2", "bad_among_accepted"):
        a, b = m[col].to_numpy(float), m[f"{col}_ref"].to_numpy(float)
        assert np.allclose(a, b, equal_nan=True), col


def test_prop32_columns_only_for_umbrella_shift_rows():
    from scorer import load_data

    df, _ = load_data()
    r, dec = run_seed(3, df)
    has = r["delta_ks"].notna()
    assert (r.loc[has, "method"] == "umbrella").all() and r.loc[has, "site"].isin(["DUKE", "ISPY1", "NACT"]).all()
    u = r[has & r.certified]
    assert ((u.alpha_q - u.alpha - u.delta_ks).abs() < 1e-12).all()
    assert (u.bound_holds.astype(bool) == (u.type1 <= u.alpha_q)).all()
    assert ((u.alpha_q_plus - np.minimum(u.alpha + u.delta_plus, 1)).abs() < 1e-12).all()
    assert (u.bound_holds_plus.astype(bool) == (u.type1 <= u.alpha_q_plus)).all()
    assert (u.delta_plus <= u.delta_ks + 1e-12).all()
    # saved test decisions reproduce the ISPY2-test Type 1 / Type 2 at the reference setting
    for rule, g in dec.groupby("rule"):
        e = error_rates(g.S, g.bad, g.t.iloc[0])
        row = r[(r.rule == rule) & (r.site == "ISPY2 test") & (r.method == "umbrella")
                & (r.alpha == REF_ALPHA) & (r.delta == REF_DELTA)].iloc[0]
        assert math.isclose(e["type1"], row.type1) and math.isclose(e["type2"], row.type2)
        assert ((g.S > g.t) == (g.accept == 1)).all() and g.patient_id.is_unique
    assert r.loc[has, "delta_ks"].between(0, 1).all() and r.loc[has, "ks_all"].between(0, 1).all()
    # oracle Type 1 never exceeds alpha
    assert (r.loc[has, "oracle_type1"] <= r.loc[has, "alpha"] + 1e-12).all()


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, f in tests:
        try:
            f()
            print(f"PASS  {name}")
        except AssertionError as ex:
            failed += 1
            print(f"FAIL  {name}: {ex}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
