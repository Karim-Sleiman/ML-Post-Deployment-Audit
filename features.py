"""Per-case quality features from the AUTOMATIC mask and the image only (never the expert mask).

    python features.py [--split all] [--workers 8] [--limit N]

Writes outputs/features.csv (one row per case). Requires scipy and scikit-image.

Notation: A = automatic mask, P0 = pre-contrast, P1 = first post-contrast.
Ring = voxels outside A within 3 mm of it (Euclidean distance transform with voxel spacing).
P0 and P1 are divided by the 99th percentile of P0 before intensity features.
Lengths in mm, areas in mm^2, volumes in mm^3. Features 1–17 are NaN when A is empty.

Implementation notes:
  * Shape/intensity features are computed on a crop around A (with a margin wider than the
    ring), which gives the same values as the full volume but is much faster.
  * The convex hull (features 8, 9) is built from the corners of A's boundary voxels, so it
    encloses whole voxels: solidity is <= 1 and single-slice masks don't make a flat hull.
  * Relative enhancement (P1 - P0) / (P0 + eps) uses eps = EPS on the scaled intensities.
"""

from __future__ import annotations

import argparse
import csv
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist
from skimage.filters import threshold_otsu
from skimage.measure import marching_cubes, mesh_surface_area

from config import DATABASE as DEFAULT_ROOT, OUTPUT_DIR
from data import MamaMiaDataset, load_nifti

RING_MM = 3.0
EPS = 1e-2  # added to scaled P0 (P0 / p99(P0)) in relative enhancement

FEATURE_NAMES = [
    # shape of A
    "volume_mm3", "n_components", "largest_component_fraction", "surface_area_mm2", "sphericity",
    "elongation", "flatness", "max_diameter_mm", "solidity", "min_distance_to_border_mm",
    # agreement between A and the image
    "contrast_to_noise", "enhancement_in", "enhancement_contrast", "enhancing_fraction",
    "boundary_gradient", "intensity_cv_in", "outside_bright_fraction",
    # acquisition and image quality
    "snr", "slice_thickness_mm", "inplane_spacing_mm",
]

_CONN26 = np.ones((3, 3, 3), dtype=bool)
_CORNERS = np.array([[i, j, k] for i in (-0.5, 0.5) for j in (-0.5, 0.5) for k in (-0.5, 0.5)])


# --------------------------------------------------------------------------- feature groups
def shape_features(m: np.ndarray, spacing: np.ndarray) -> dict[str, float]:
    """Features 1–9 on a (cropped) boolean mask."""
    voxel_vol = float(np.prod(spacing))
    volume = m.sum() * voxel_vol

    labels, n = ndimage.label(m, structure=_CONN26)
    sizes = np.bincount(labels.ravel())[1:]

    verts, faces, _, _ = marching_cubes(np.pad(m, 1).astype(np.float32), 0.5, spacing=tuple(spacing))
    surface = mesh_surface_area(verts, faces)
    sphericity = math.pi ** (1 / 3) * (6 * volume) ** (2 / 3) / surface if surface > 0 else math.nan

    coords = np.argwhere(m) * spacing
    if len(coords) >= 2:
        l1, l2, l3 = np.sort(np.linalg.eigvalsh(np.cov(coords, rowvar=False)))[::-1]
        l2, l3 = max(l2, 0.0), max(l3, 0.0)  # clip tiny negative round-off
        elongation = math.sqrt(l2 / l1) if l1 > 0 else math.nan
        flatness = math.sqrt(l3 / l1) if l1 > 0 else math.nan
    else:
        elongation = flatness = math.nan

    boundary = m & ~ndimage.binary_erosion(m)
    pts = np.unique(((np.argwhere(boundary)[:, None, :] + _CORNERS[None]).reshape(-1, 3)) * spacing, axis=0)
    hull = ConvexHull(pts)
    max_diameter = float(pdist(pts[hull.vertices]).max())

    return {
        "volume_mm3": volume,
        "n_components": n,
        "largest_component_fraction": sizes.max() / sizes.sum(),
        "surface_area_mm2": surface,
        "sphericity": sphericity,
        "elongation": elongation,
        "flatness": flatness,
        "max_diameter_mm": max_diameter,
        "solidity": volume / hull.volume,
    }


def min_distance_to_border(mask_idx: tuple[np.ndarray, ...], shape, spacing: np.ndarray) -> float:
    """Feature 10: smallest distance (mm) from any A voxel to the image edge, over all axes."""
    return float(min(
        min(idx.min(), n - 1 - idx.max()) * s for idx, n, s in zip(mask_idx, shape, spacing)
    ))


def agreement_features(p0: np.ndarray, p1: np.ndarray, m: np.ndarray, spacing: np.ndarray,
                       ring_mm: float = RING_MM, eps: float = EPS) -> dict[str, float]:
    """Features 11–17 on cropped, scaled P0/P1 and the cropped mask."""
    ring = ~m & (ndimage.distance_transform_edt(~m, sampling=spacing) <= ring_mm)
    p1_in = p1[m]
    re = (p1 - p0) / (p0 + eps)
    re_in = re[m]

    boundary = m & ~ndimage.binary_erosion(m)
    grad = np.sqrt(sum(g ** 2 for g in np.gradient(p1, *spacing)))

    out = {
        "enhancement_in": float(re_in.mean()),
        "boundary_gradient": float(grad[boundary].mean()),
        "intensity_cv_in": float(p1_in.std() / p1_in.mean()) if p1_in.mean() != 0 else math.nan,
    }
    if ring.any():
        p1_ring, re_ring = p1[ring], re[ring]
        std_ring = p1_ring.std()
        out.update({
            "contrast_to_noise": float((p1_in.mean() - p1_ring.mean()) / std_ring) if std_ring > 0 else math.nan,
            "enhancement_contrast": float(re_in.mean() - re_ring.mean()),
            "enhancing_fraction": float((re_in > np.percentile(re_ring, 90)).mean()),
            "outside_bright_fraction": float((p1_ring > np.median(p1_in)).mean()),
        })
    else:  # A fills the whole image
        out.update(dict.fromkeys(
            ["contrast_to_noise", "enhancement_contrast", "enhancing_fraction", "outside_bright_fraction"],
            math.nan))
    return out


def image_features(p1: np.ndarray, spacing: np.ndarray) -> dict[str, float]:
    """Features 18–20 (do not depend on A). SNR is scale-invariant, so raw P1 is used."""
    body = p1 > threshold_otsu(p1)
    bg_std = p1[~body].std() if (~body).any() else 0.0
    slice_axis = int(np.argmax(spacing))
    return {
        "snr": float(p1[body].mean() / bg_std) if bg_std > 0 else math.nan,
        "slice_thickness_mm": float(spacing[slice_axis]),
        "inplane_spacing_mm": float(np.delete(spacing, slice_axis).mean()),
    }


# --------------------------------------------------------------------------- per case
def compute_features(p0: np.ndarray, p1: np.ndarray, mask: np.ndarray, spacing,
                     ring_mm: float = RING_MM, eps: float = EPS) -> dict[str, float]:
    """All 20 features for one case. ``mask`` is the automatic mask; arrays share one grid."""
    spacing = np.asarray(spacing, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    feats = dict.fromkeys(FEATURE_NAMES, math.nan)
    feats.update(image_features(p1, spacing))
    if not mask.any():
        return feats

    # Crop around A with a margin covering the ring plus one voxel for gradients / erosion.
    idx = np.nonzero(mask)
    margin = np.ceil(ring_mm / spacing).astype(int) + 2
    crop = tuple(slice(max(i.min() - k, 0), min(i.max() + k + 1, n))
                 for i, k, n in zip(idx, margin, mask.shape))
    m = mask[crop]

    scale = float(np.percentile(p0, 99))
    scale = scale if scale > 0 else 1.0
    p0c = p0[crop].astype(np.float32) / scale
    p1c = p1[crop].astype(np.float32) / scale

    feats.update(shape_features(m, spacing))
    feats["min_distance_to_border_mm"] = min_distance_to_border(idx, mask.shape, spacing)
    feats.update(agreement_features(p0c, p1c, m, spacing, ring_mm, eps))
    return feats


# --------------------------------------------------------------------------- dataset run
_DS: MamaMiaDataset | None = None
_MASK_DIR: Path | None = None   # --masks: read <PID>.nii.gz from here instead of the provided automatic masks


def _dataset_kwargs(root, split) -> dict:
    # Automatic masks only; quality scores are excluded because they are computed vs. the expert.
    return dict(root=root, split=split, phases=(0, 1), label_source="automatic",
                normalization=None, crop_to_breast=False, include_quality_scores=False)


def _init_worker(kwargs: dict, mask_dir: Path | None = None) -> None:
    global _DS, _MASK_DIR
    _DS = MamaMiaDataset(**kwargs)
    _MASK_DIR = mask_dir


def _case(idx: int) -> dict:
    pid = _DS.patient_ids[idx]
    meta = _DS.metadata[pid]
    row = {"patient_id": pid, "dataset": meta.get("dataset"), "site": meta.get("site"),
           **dict.fromkeys(FEATURE_NAMES, math.nan), "error": ""}
    try:
        sample = _DS[idx]
        image = sample["image"].numpy()
        mask = sample["label"].numpy()[0] > 0.5
        if _MASK_DIR is not None:
            mask = load_nifti(_MASK_DIR / f"{pid}.nii.gz")[0] > 0.5
            if mask.shape != image.shape[1:]:
                raise ValueError(f"mask shape {mask.shape} != image shape {image.shape[1:]}")
        row.update(compute_features(image[0], image[1], mask, sample["spacing"]))
    except Exception as e:  # keep going; report the failure in the CSV
        row["error"] = f"{type(e).__name__}: {e}"
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--split", default="all", choices=["train", "test", "all"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="only the first N cases (for a quick test)")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR / "features.csv")
    parser.add_argument("--masks", type=Path, default=None,
                        help="folder of <PID>.nii.gz masks to use instead of the provided automatic masks; "
                             "cases without a mask file there are skipped")
    args = parser.parse_args()

    kwargs = _dataset_kwargs(args.root, args.split)
    ds = MamaMiaDataset(**kwargs)
    print(ds)
    if ds.skipped:
        print("  skipped:", ds.skipped)
    indices = list(range(len(ds)))[: args.limit]
    if args.masks is not None:
        no_mask = [ds.patient_ids[i] for i in indices if not (args.masks / f"{ds.patient_ids[i]}.nii.gz").exists()]
        indices = [i for i in indices if ds.patient_ids[i] not in set(no_mask)]
        print(f"Masks from {args.masks}; skipped (no mask file): {no_mask}")

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                             initargs=(kwargs, args.masks)) as pool:
        rows = []
        for i, row in enumerate(pool.map(_case, indices, chunksize=2), 1):
            rows.append(row)
            if row["error"]:
                print(f"  FAILED {row['patient_id']}: {row['error']}")
            if i % 50 == 0 or i == len(indices):
                print(f"  {i}/{len(indices)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    n_empty = sum(math.isnan(r["volume_mm3"]) and not r["error"] for r in rows)
    print(f"Saved {len(rows)} cases -> {args.out} (empty automatic masks: {n_empty}, "
          f"failed: {sum(bool(r['error']) for r in rows)})")


if __name__ == "__main__":
    main()
