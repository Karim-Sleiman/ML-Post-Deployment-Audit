"""Tests for umbrella.py, including the simulation sanity test.

    python tests/test_umbrella.py      # no pytest needed
    python -m pytest tests/            # if pytest is installed
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from umbrella import (  # noqa: E402
    ALPHAS, DELTAS, SIM_NS, error_rates, fixed_threshold, n_min, naive_threshold, simulate, umbrella_k,
    umbrella_threshold, v, wilson,
)

N_SIMS = 10_000
MC_MARGIN = 0.01


def test_n_min_values():
    expected = {(0.05, 0.05): 59, (0.05, 0.1): 45, (0.1, 0.05): 29, (0.1, 0.1): 22, (0.2, 0.05): 14, (0.2, 0.1): 11}
    for (alpha, delta), n in expected.items():
        assert n_min(alpha, delta) == n, (alpha, delta, n_min(alpha, delta))


def test_v_matches_binomial_tail_and_is_decreasing():
    n, alpha = 50, 0.1
    ks = np.arange(1, n + 1)
    vals = v(ks, n, alpha)
    assert np.all(np.diff(vals) <= 1e-12)
    # direct sum for one k
    k = 45
    direct = sum(math.comb(n, j) * (1 - alpha) ** j * alpha ** (n - j) for j in range(k, n + 1))
    assert abs(float(v(k, n, alpha)) - direct) < 1e-12
    # v(n) = (1 - alpha)^n
    assert abs(float(v(n, n, alpha)) - (1 - alpha) ** n) < 1e-12


def test_k_star_is_smallest_valid_k():
    for n in (30, 59, 100, 250):
        for alpha in ALPHAS:
            for delta in DELTAS:
                k = umbrella_k(n, alpha, delta)
                if n < n_min(alpha, delta):
                    assert k is None
                    continue
                assert v(k, n, alpha) <= delta
                assert k == 1 or v(k - 1, n, alpha) > delta


def test_cannot_certify_below_n_min():
    rng = np.random.default_rng(0)
    for alpha in ALPHAS:
        for delta in DELTAS:
            nm = n_min(alpha, delta)
            th = umbrella_threshold(rng.random(nm - 1), alpha, delta)
            assert th.t is None and th.k is None and "cannot certify" in th.reason
            assert umbrella_threshold(rng.random(nm), alpha, delta).t is not None
    assert umbrella_threshold([], 0.1, 0.05).t is None


def test_threshold_is_order_statistic():
    scores = np.array([0.9, 0.1, 0.5, 0.3, 0.7] * 20)  # n = 100
    th = umbrella_threshold(scores, 0.1, 0.05)
    assert th.t == np.sort(scores)[th.k - 1]
    nv = naive_threshold(scores, 0.1)
    assert nv.k == 90 and nv.t == np.sort(scores)[89]
    assert th.k >= nv.k  # umbrella is never less conservative than naive
    assert fixed_threshold(scores).t == 0.5


def test_error_rates_and_wilson():
    s = np.array([0.2, 0.6, 0.8, 0.4, 0.9, 0.5])
    y = np.array([1, 1, 1, 0, 0, 0])            # 1 = bad
    e = error_rates(s, y, 0.5)                   # accept if S > 0.5
    assert e["bad_accepted"] == 2 and e["n_bad"] == 3 and math.isclose(e["type1"], 2 / 3)
    assert e["good_rejected"] == 2 and e["n_good"] == 3 and math.isclose(e["type2"], 2 / 3)  # 0.4 and 0.5 rejected
    lo, hi = wilson(2, 3)
    assert 0 <= lo < 2 / 3 < hi <= 1
    lo, hi = wilson(0, 50)
    assert abs(lo) < 1e-12 and 0 < hi < 0.1
    # accepted: 0.6, 0.8 (bad), 0.9 (good) -> 2 bad among 3 accepted
    assert e["n_accepted"] == 3 and math.isclose(e["bad_among_accepted"], 2 / 3)
    assert e["baa_lo"] < 2 / 3 < e["baa_hi"]
    assert math.isnan(error_rates(s, y, 1.0)["bad_among_accepted"])  # nothing accepted
    assert math.isnan(error_rates(s, y, None)["type1"])
    assert math.isnan(error_rates(s, y, None)["bad_among_accepted"])


def test_simulation_umbrella_controls_violation_and_naive_does_not():
    for n in SIM_NS:
        for alpha in ALPHAS:
            for delta in DELTAS:
                res = simulate(n, alpha, delta, N_SIMS, seed=0)
                naive_rate = float(np.mean(res["naive"] > alpha))
                assert naive_rate > 0.3, (n, alpha, naive_rate)
                if n < n_min(alpha, delta):
                    assert res["umbrella"] is None
                    continue
                rate = float(np.mean(res["umbrella"] > alpha))
                assert rate <= delta + MC_MARGIN, (n, alpha, delta, rate)


if __name__ == "__main__":
    tests = [(name, f) for name, f in sorted(globals().items()) if name.startswith("test_") and callable(f)]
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
