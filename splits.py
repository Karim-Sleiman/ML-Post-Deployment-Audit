"""ISPY2 train / calibration / test split for the mask-quality scorer.

Only ISPY2 (the training site, P) is split. DUKE, ISPY1 and NACT are shift sites (Q): they are
never split, only scored. The calibration split is used only to choose the acceptance
threshold, never for fitting or tuning (see CLAUDE.md, "Decisions").
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

TRAIN_SITE = "ISPY2"
SHIFT_SITES = ("DUKE", "ISPY1", "NACT")
SPLITS = ("train", "calibration", "test")


def split_ispy2(df: pd.DataFrame, label_col: str, seed: int,
                fractions: tuple[float, float, float] = (0.6, 0.2, 0.2)) -> dict[str, list[str]]:
    """Split ISPY2 patients into train / calibration / test, stratified by ``label_col``.

    ``df`` needs columns patient_id, collection and ``label_col`` (1 = bad mask), one row per
    patient. Patients with a missing label are left out. IDs are sorted before splitting, so
    the result depends only on (patients, labels, seed, fractions), not on row order.
    Returns {"train": [...], "calibration": [...], "test": [...]} of patient IDs.
    """
    if abs(sum(fractions) - 1) > 1e-9 or min(fractions) <= 0:
        raise ValueError(f"fractions must be positive and sum to 1, got {fractions}")
    p = df[df["collection"] == TRAIN_SITE][["patient_id", label_col]].dropna(subset=[label_col])
    if p["patient_id"].duplicated().any():
        raise ValueError("split_ispy2 expects one row per patient")
    p = p.sort_values("patient_id")
    ids, y = p["patient_id"].to_numpy(), p[label_col].astype(int).to_numpy()

    f_train, f_calib, f_test = fractions
    train, rest, _, y_rest = train_test_split(ids, y, train_size=f_train, stratify=y, random_state=seed)
    calib, test = train_test_split(rest, train_size=f_calib / (f_calib + f_test), stratify=y_rest,
                                   random_state=seed)
    out = {"train": sorted(train), "calibration": sorted(calib), "test": sorted(test)}
    assert not (set(out["train"]) & set(out["calibration"]) | set(out["train"]) & set(out["test"])
                | set(out["calibration"]) & set(out["test"])), "split overlap"
    return out


def split_column(df: pd.DataFrame, splits: dict[str, list[str]]) -> pd.Series:
    """Per-row split name: train / calibration / test for ISPY2, 'shift' for other sites,
    'unlabelled' for ISPY2 patients left out of the split (missing label)."""
    lookup = {pid: name for name, ids in splits.items() for pid in ids}
    s = df["patient_id"].map(lookup)
    s = s.where(s.notna(), df["collection"].map(lambda c: "unlabelled" if c == TRAIN_SITE else "shift"))
    return s
