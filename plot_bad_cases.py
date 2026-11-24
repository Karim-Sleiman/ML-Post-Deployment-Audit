"""Plot random bad cases: axial slice with expert (GT) and automatic mask contours.

    python plot_bad_cases.py [--n 5] [--seed 0] [--phase 1]

Reads outputs/bad_cases.csv (written by check.py) and saves outputs/bad_cases.png.
For each case, the axial slice with the largest combined expert+automatic mask area is shown,
cropped around both masks. Volumes are reoriented to RAS and displayed in radiological
convention (anterior up, patient left on image right).
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.lines import Line2D

from config import DATABASE as DEFAULT_ROOT, OUTPUT_DIR

GT_COLOR = "#2ca02c"    # expert
AUTO_COLOR = "#d62728"  # automatic


def load_ras(path: Path) -> np.ndarray:
    """Load a volume reoriented to RAS, so axis 2 is the axial (inferior→superior) axis."""
    return np.asarray(nib.as_closest_canonical(nib.load(str(path))).dataobj, dtype=np.float32)


def to_display(axial: np.ndarray) -> np.ndarray:
    """RAS axial slice (x=R, y=A) -> image rows anterior-at-top, patient left on image right."""
    return axial.T[::-1, ::-1]


def crop_box(mask2d: np.ndarray, margin: int = 25, min_size: int = 96) -> tuple[slice, slice]:
    rows, cols = np.nonzero(mask2d)
    out = []
    for idx, n in ((rows, mask2d.shape[0]), (cols, mask2d.shape[1])):
        lo, hi = idx.min() - margin, idx.max() + margin
        if hi - lo < min_size:  # pad small tumours so there's some context
            c = (lo + hi) // 2
            lo, hi = c - min_size // 2, c + min_size // 2
        out.append(slice(max(lo, 0), min(hi, n)))
    return tuple(out)


def plot_case(ax, root: Path, row: dict, phase: int) -> None:
    pid = row["patient_id"]
    image = load_ras(root / "images" / pid / f"{pid}_{phase:04d}.nii.gz")
    gt = load_ras(root / "segmentations" / "expert" / f"{pid}.nii.gz") > 0.5
    auto = load_ras(root / "segmentations" / "automatic" / f"{pid}.nii.gz") > 0.5

    area = (gt | auto).sum(axis=(0, 1))
    z = int(area.argmax()) if area.any() else image.shape[2] // 2
    img, g, a = (to_display(v[:, :, z]) for v in (image, gt, auto))

    if (g | a).any():
        r, c = crop_box(g | a)
        img, g, a = img[r, c], g[r, c], a[r, c]

    lo, hi = np.percentile(img, (1, 99.5))
    ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
    for m, color in ((g, GT_COLOR), (a, AUTO_COLOR)):
        if m.any():
            ax.contour(m.astype(float), levels=[0.5], colors=color, linewidths=1.5)

    notes = []
    if not g.any():
        notes.append("no GT on slice")
    if not a.any():
        notes.append("no auto on slice")
    title = f"{pid}\nDice {float(row['dice']):.3f} · slice {z}"
    if notes:
        title += "\n" + ", ".join(notes)
    ax.set_title(title, fontsize=9)
    ax.set_axis_off()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--bad-csv", type=Path, default=OUTPUT_DIR / "bad_cases.csv")
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--seed", type=int, default=None, help="set for a reproducible selection")
    parser.add_argument("--phase", type=int, default=1, help="DCE phase to display (1 = first post-contrast)")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR / "bad_cases.png")
    args = parser.parse_args()

    with open(args.bad_csv, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["dice"]]
    if not rows:
        raise SystemExit(f"No cases in {args.bad_csv}")
    picked = random.Random(args.seed).sample(rows, min(args.n, len(rows)))

    root = Path(args.root).expanduser()
    fig, axes = plt.subplots(1, len(picked), figsize=(3.6 * len(picked), 4.2), squeeze=False)
    for ax, row in zip(axes[0], picked):
        plot_case(ax, root, row, args.phase)

    fig.legend(
        handles=[Line2D([], [], color=GT_COLOR, lw=2, label="Expert (GT)"),
                 Line2D([], [], color=AUTO_COLOR, lw=2, label="Automatic")],
        loc="lower center", ncol=2, frameon=False,
    )
    fig.suptitle(f"Random bad cases — axial, DCE phase {args.phase}", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"Saved {args.out}: {[r['patient_id'] for r in picked]}")
    plt.show()


if __name__ == "__main__":
    main()
