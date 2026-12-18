"""Tests for the scorer option (scorer.py) and scorers.py.

    python tests/test_scorers.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from features import FEATURE_NAMES  # noqa: E402
from scorer import SCORERS, GMMBayes, fit, score  # noqa: E402
from scorers import run_one, tie_share  # noqa: E402


def synthetic(n_ispy2: int = 300, n_site: int = 60, seed: int = 0) -> pd.DataFrame:
    """Fake feature table: failed masks (label 1) shifted in the first 5 features; some NaNs."""
    rng = np.random.default_rng(seed)
    rows = []
    for site, n in (("ISPY2", n_ispy2), ("DUKE", n_site), ("ISPY1", n_site), ("NACT", n_site)):
        y = (rng.random(n) < 0.4).astype(int)
        x = rng.normal(size=(n, len(FEATURE_NAMES)))
        x[:, :5] += 1.2 * y[:, None] + (0.3 if site != "ISPY2" else 0)
        df = pd.DataFrame(x, columns=FEATURE_NAMES)
        df.insert(0, "collection", site)
        df.insert(0, "patient_id", [f"{site}_{i:04d}" for i in range(n)])
        df["bad_dice"] = y
        rows.append(df)
    df = pd.concat(rows, ignore_index=True)
    df.loc[::37, FEATURE_NAMES[3]] = np.nan   # imputer must handle missing features
    return df


def test_every_scorer_gives_p_good():
    df = synthetic()
    tr = df[df.collection == "ISPY2"]
    for name in SCORERS:
        s = score(fit(tr, "bad_dice", name), df)
        assert s.shape == (len(df),) and np.all((s >= 0) & (s <= 1)), name
        y = df.bad_dice.to_numpy()
        assert s[y == 0].mean() > s[y == 1].mean() + 0.1, f"{name}: S should be higher for good masks"


def test_default_is_logistic():
    df = synthetic()
    tr = df[df.collection == "ISPY2"]
    assert np.array_equal(score(fit(tr, "bad_dice"), df), score(fit(tr, "bad_dice", "logistic"), df))


def test_gmm_bic_and_bayes():
    rng = np.random.default_rng(1)
    good = np.vstack([rng.normal(-4, 0.5, (200, 2)), rng.normal(4, 0.5, (200, 2))])   # two clear clusters
    bad = rng.normal(0, 0.5, (100, 2))                                                 # one cluster
    X, y = np.vstack([good, bad]), np.r_[np.zeros(400, int), np.ones(100, int)]
    m = GMMBayes().fit(X, y)
    assert m.n_components_ == [2, 1], m.n_components_
    p = m.predict_proba(X)
    assert np.allclose(p.sum(axis=1), 1) and p[:400, 0].mean() > 0.95 and p[400:, 1].mean() > 0.95
    assert np.isclose(np.exp(m.log_prior_[1]), 0.2)                                     # training class share


def test_tie_share():
    assert tie_share(np.array([0.1, 0.1, 0.2, 0.3])) == 0.5
    assert tie_share(np.array([0.1, 0.2])) == 0.0
    assert math.isnan(tie_share(np.array([])))


def test_run_one_matches_run_split():
    from experiments_extra import run_split
    df = synthetic()
    for name in ("logistic", "random_forest", "gmm"):
        out = run_one(3, df, "bad_dice", name)   # raises if its refit differs from run_split
        ref = run_split(3, df, rule="bad_dice", scorer=name)
        assert np.allclose(out["exp2"].type1, [r["type1"] for r in ref["exp2"]], equal_nan=True)
        dec = out["decisions"]
        assert set(dec.patient_id.str[:5]) == {"ISPY2"} and len(dec) == 60
        t = dec.t.iloc[0]
        if not pd.isna(t):
            assert ((dec.S > t).astype(int) == dec.accept).all()
        assert set(out["auc"].group) == {"ISPY2 train", "ISPY2 calibration", "ISPY2 test", "DUKE", "ISPY1", "NACT"}


def test_default_run_split_unchanged():
    from experiments_extra import run_split
    df = synthetic()
    a, b = run_split(2, df), run_split(2, df, rule="bad_dice", scorer="logistic")
    assert [r["type1"] for r in a["exp1"]] == [r["type1"] for r in b["exp1"]]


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
