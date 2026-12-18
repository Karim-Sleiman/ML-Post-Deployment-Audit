"""Tests for segment.py.

    python tests/test_segment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
import segment as S  # noqa: E402


def test_crop_resample_roundtrip():
    """Expert mask -> crop -> 1x1x2 mm -> back to the original grid keeps the mask (Dice > 0.9)."""
    from check import load_mask

    for pid in ("ISPY2_100899", "DUKE_001"):
        meta = S.preprocess_case(pid)
        lab = np.load(S.PRE_DIR / pid / "label.npy")
        img = np.load(S.PRE_DIR / pid / "image.npy")
        assert img.shape == (len(S.PHASES), *meta["resampled_shape"]) and lab.shape == tuple(meta["resampled_shape"])
        assert np.isfinite(img).all() and abs(float(img.astype(np.float32).mean())) < 0.05
        back = S.to_original_grid(lab.astype(np.float32), meta)
        expert = load_mask(S.ROOT / "segmentations" / "expert" / f"{pid}.nii.gz")
        assert back.shape == expert.shape
        d = S.dice_np(back, expert)
        assert d > 0.9, (pid, d)


def test_folds():
    cases = S.case_ids()
    folds = S.make_folds(cases)
    assert set(p.split("_")[0] for p in folds) == {S.TRAIN_SITE}
    sizes = np.bincount(list(folds.values()))
    assert len(sizes) == S.N_FOLDS and sizes.max() - sizes.min() <= 1
    assert len(folds) == int(((cases.site == S.TRAIN_SITE) & cases.has_phases).sum())


def test_models_forward():
    import torch

    x = torch.randn(1, len(S.PHASES), *S.PATCH, device="cuda")
    for name in S.MODELS:
        m = S.build_model(name).cuda().eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            y = m(x)
        assert tuple(y.shape) == (1, 2, *S.PATCH), (name, y.shape)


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
