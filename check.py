"""Dice overlap between the automatic and expert MAMA-MIA segmentations, per case.

    python check.py [--root ~/datasets/MAMA-MIA] [--workers 8] [-t 0.9]

Outputs go to config.OUTPUT_DIR (outputs/): dice_scores.csv and bad_cases.csv.

Dice = 2|A ∩ E| / (|A| + |E|), in [0, 1]. If both masks are empty, Dice is 1.0.
Writes one row per case (patient_id, dataset, dice, voxel counts, error) and prints a summary.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

from config import DATABASE as DEFAULT_ROOT, OUTPUT_DIR


def dice_score(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    total = a.sum() + b.sum()
    if total == 0:
        return 1.0
    return float(2.0 * np.logical_and(a, b).sum() / total)


def load_mask(path: Path) -> np.ndarray:
    return np.asarray(nib.load(str(path)).dataobj) > 0.5


def case_dice(args: tuple[str, Path, Path]) -> dict:
    pid, auto_path, expert_path = args
    row = {"patient_id": pid, "dataset": pid.split("_")[0], "dice": None,
           "auto_voxels": None, "expert_voxels": None, "error": ""}
    try:
        auto, expert = load_mask(auto_path), load_mask(expert_path)
        if auto.shape != expert.shape:
            raise ValueError(f"shape mismatch auto {auto.shape} vs expert {expert.shape}")
        row.update(dice=dice_score(auto, expert),
                   auto_voxels=int(auto.sum()), expert_voxels=int(expert.sum()))
    except Exception as e:  # keep going; report the failure in the CSV
        row["error"] = str(e)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR / "dice_scores.csv")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("-t", "--threshold", type=float, default=0.9,
                        help="cases with Dice below this are written to --bad-out (default 0.9)")
    parser.add_argument("--bad-out", type=Path, default=OUTPUT_DIR / "bad_cases.csv")
    args = parser.parse_args()
    for path in (args.out, args.bad_out):
        path.parent.mkdir(parents=True, exist_ok=True)

    seg = Path(args.root).expanduser() / "segmentations"
    expert = {p.name.removesuffix(".nii.gz"): p for p in (seg / "expert").glob("*.nii.gz")}
    auto = {p.name.removesuffix(".nii.gz"): p for p in (seg / "automatic").glob("*.nii.gz")}
    pids = sorted(expert.keys() & auto.keys())
    for name, missing in (("automatic", expert.keys() - auto.keys()), ("expert", auto.keys() - expert.keys())):
        if missing:
            print(f"No {name} mask for {len(missing)} case(s): {sorted(missing)}")

    jobs = [(pid, auto[pid], expert[pid]) for pid in pids]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(case_dice, jobs, chunksize=4))

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    ok = [r for r in rows if r["dice"] is not None]
    failed = [r for r in rows if r["error"]]
    print(f"Computed Dice for {len(ok)}/{len(rows)} cases -> {args.out}")
    for r in failed:
        print(f"  FAILED {r['patient_id']}: {r['error']}")

    def summary(name: str, vals: list[float]) -> None:
        v = np.array(vals)
        print(f"{name:<8} n={len(v):<5} mean={v.mean():.4f}  median={np.median(v):.4f}  "
              f"std={v.std():.4f}  min={v.min():.4f}  max={v.max():.4f}")

    summary("ALL", [r["dice"] for r in ok])
    for ds in sorted({r["dataset"] for r in ok}):
        summary(ds, [r["dice"] for r in ok if r["dataset"] == ds])

    write_bad_cases(ok, args.threshold, args.bad_out)


def write_bad_cases(rows: list[dict], t: float, out: Path) -> None:
    """Write cases with Dice < t to ``out``, worst first, and print a per-dataset count."""
    bad = sorted((r for r in rows if r["dice"] < t), key=lambda r: r["dice"])
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(bad)

    print(f"\nBad cases (Dice < {t}): {len(bad)}/{len(rows)} ({100 * len(bad) / len(rows):.1f}%) -> {out}")
    for ds in sorted({r["dataset"] for r in rows}):
        n_ds = sum(r["dataset"] == ds for r in rows)
        n_bad = sum(r["dataset"] == ds for r in bad)
        print(f"  {ds:<8} {n_bad}/{n_ds} ({100 * n_bad / n_ds:.1f}%)")


if __name__ == "__main__":
    main()
