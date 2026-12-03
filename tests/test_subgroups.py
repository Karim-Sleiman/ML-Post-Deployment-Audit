"""Tests for subgroups.py.

    python tests/test_subgroups.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from subgroups import (  # noqa: E402
    VARIABLES, age_group, auc_good, density_level, ethnicity_level, field_level, menopause_level,
    per_seed_group_metrics,
)


def test_mappings():
    assert [age_group(a) for a in (25, 40, 49.9, 50, 65, 70, 88, None)] == \
        ["<40", "40-49", "40-49", "50-59", "60-69", ">=70", ">=70", "unknown"]
    assert menopause_level("pre (<6 months since LMP AND ...)") == "pre"
    assert menopause_level("pre (< 6 months since LMP AND ...)") == "pre"
    assert menopause_level("peri (6-12 months ...)") == "peri" and menopause_level("post") == "post"
    assert menopause_level(np.nan) == "unknown"
    assert density_level("C") == "C" and density_level("b") == "B" and density_level(np.nan) == "unknown"
    assert ethnicity_level("multiple race") == "other" and ethnicity_level("asian") == "asian"
    assert field_level(1.5) == "1.5 T" and field_level(3) == "3.0 T"


def test_auc_matches_sklearn():
    rng = np.random.default_rng(0)
    for _ in range(20):
        y = rng.integers(0, 2, 40)
        s = rng.random(40).round(1)  # with ties
        if 0 < y.sum() < len(y):
            assert math.isclose(auc_good(y, s), roc_auc_score(1 - y, s))
    assert math.isnan(auc_good(np.array([1, 1]), np.array([0.2, 0.3])))


def test_group_counts_add_up_to_overall():
    dec = pd.DataFrame({"seed": 0, "rule": "bad_dice", "patient_id": [f"p{i}" for i in range(8)],
                        "S": [0.9, 0.8, 0.2, 0.7, 0.95, 0.1, 0.6, 0.85], "bad": [0, 1, 1, 0, 0, 1, 1, 0], "t": 0.65})
    dec["accept"] = (dec.S > dec.t).astype(int)
    groups = pd.DataFrame({"patient_id": dec.patient_id, **{v: ["a", "b"] * 4 for v in VARIABLES}})
    pg = per_seed_group_metrics(dec, groups)
    for var in VARIABLES:
        g = pg[pg.variable == var]
        assert g.n.sum() == 8 and g.n_bad.sum() == 4 and g.bad_accepted.sum() == 1  # only p1 (S 0.8) is bad & accepted
        assert g.good_rejected.sum() == 0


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
