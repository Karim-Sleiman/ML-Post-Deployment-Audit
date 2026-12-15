"""Tests for experiments_extra.py.

    python tests/test_experiments_extra.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments_extra import ALPHA, DELTA, fmt, run_split, to_latex  # noqa: E402
from umbrella import n_min  # noqa: E402


def test_format_and_latex():
    assert fmt(0.12345) == "0.123" and fmt(29) == "29" and fmt(math.nan) == "--" and fmt(None) == "--"
    tex = to_latex([["a", "0.100"]], ["Threshold", "Type I"], "Cap", "tab:extra_exp9", "lc")
    lines = tex.splitlines()
    assert lines.index("\\caption{Cap}") < lines.index("\\begin{tabular}{lc}")  # caption above the table
    for tok in ("\\toprule", "\\midrule", "\\bottomrule", "\\label{tab:extra_exp9}", "a & 0.100 \\\\"):
        assert tok in tex


def test_split0_rules():
    from scorer import load_data

    df, _ = load_data()
    out = run_split(0, df)
    for r in out["exp1"]:
        a2 = ALPHA - r["delta"]
        expect = a2 > 0 and r["n_cal_class0"] >= n_min(a2, DELTA)
        assert r["adapted_exists"] == expect
        if r["adapted_exists"]:
            assert r["t_adapted"] >= r["t"]  # smaller alpha -> stricter threshold
        assert r["bound_holds"] == (r["type1"] <= min(ALPHA + r["delta"], 1))
    rnd = [r for r in out["exp2"] if r["method"] == "random"][0]
    assert rnd["certified"] and 0 <= rnd["type1"] <= 1 and rnd["type2"] > 0.5
    e3 = {r["alpha"]: r for r in out["exp3"]}
    assert not e3[0.01]["certified"] and e3[0.01]["n_min"] == 299
    assert e3[0.1]["certified"]
    # deterministic: same split, same random draws
    again = run_split(0, df)
    assert np.isclose([r["type1"] for r in again["exp2"]], [r["type1"] for r in out["exp2"]], equal_nan=True).all()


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
