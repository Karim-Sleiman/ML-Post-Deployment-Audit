"""Tests for delta_margin.py (Delta_plus and the DKW margin).

    python tests/test_delta_margin.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from delta_margin import DELTA_PRIME, delta_plus, dkw_eps  # noqa: E402


def brute_delta_plus(p, a):
    grid = np.concatenate([p, a])
    return max(np.mean(p <= t) - np.mean(a <= t) for t in grid)


def test_delta_plus_hand_example():
    p = np.array([0.1, 0.2, 0.3, 0.4])
    a = np.array([0.35, 0.5])                       # A scores higher -> positive
    # at t = 0.3: F_P = 0.75, F_A = 0 -> 0.75 (the max)
    assert math.isclose(delta_plus(p, a), 0.75)
    assert delta_plus(a, p) == 0.0                  # P above A: never positive, max is 0 at the top


def test_delta_plus_matches_brute_force_and_is_one_sided():
    rng = np.random.default_rng(0)
    for _ in range(200):
        p, a = rng.random(rng.integers(1, 40)), rng.random(rng.integers(1, 40))
        if rng.random() < 0.3:                       # ties
            p, a = np.round(p, 1), np.round(a, 1)
        v = delta_plus(p, a)
        assert math.isclose(v, brute_delta_plus(p, a), abs_tol=1e-12)
        assert 0 <= v <= 1
    assert delta_plus(np.array([0.5]), np.array([0.5])) == 0.0


def test_dkw_eps():
    c = math.log(1 / DELTA_PRIME) / 2
    assert math.isclose(dkw_eps(84, 63), math.sqrt(c / 84) + math.sqrt(c / 63))
    assert math.isclose(dkw_eps(100, 100, 0.025), 2 * math.sqrt(math.log(40) / 200))
    assert dkw_eps(400, 400) < dkw_eps(100, 100)    # shrinks with n
    assert math.isnan(dkw_eps(0, 10))


def test_dkw_coverage_simulation():
    """One-sided DKW: P(sup_t F_n(t) - F(t) > sqrt(ln(1/d)/2n)) <= d (uniform scores)."""
    rng = np.random.default_rng(1)
    n, d = 30, DELTA_PRIME
    e = math.sqrt(math.log(1 / d) / (2 * n))
    x = np.sort(rng.random((20_000, n)), axis=1)
    sup = (np.arange(1, n + 1) / n - x).max(axis=1)      # sup_t F_n(t) - t
    assert np.mean(sup > e) <= d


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
