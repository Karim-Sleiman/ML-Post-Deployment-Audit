"""PyTorch data loading for the MAMA-MIA breast DCE-MRI dataset.

Expected layout (as downloaded from Synapse)::

    MAMA-MIA/
        images/<PID>/<PID>_000{k}.nii.gz      DCE phase k (0 = pre-contrast, 1.. = post-contrast)
        segmentations/expert/<PID>.nii.gz     expert tumour masks
        segmentations/automatic/<PID>.nii.gz  preliminary automatic masks
        patient_info_files/<PID>.json         clinical / imaging metadata + breast bounding box
        train_test_splits.csv                 columns: train_split, test_split
        preliminary_automatic_segmentations_quality_scores.csv

Notes on the data:
  * Patients have between 2 and 6 DCE phases; patients lacking any requested phase are skipped.
  * Volumes differ in shape and spacing across (and within) sites, so the default DataLoader
    uses batch_size=1. Use a ``transform`` that crops/resamples to a fixed size for larger batches.
  * ``breast_coordinates`` in the JSON files use x/y/z to mean array axes 2/1/0 of the
    nibabel-loaded volume (they come from a SimpleITK (z, y, x) array). We treat them as
    inclusive bounds.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

try:
    from config import DATABASE as DEFAULT_ROOT
except ImportError:  # pragma: no cover
    DEFAULT_ROOT = "~/datasets/MAMA-MIA"

SPLITS = ("train", "test", "all")
LABEL_SOURCES = ("expert", "automatic", None)
NORMALIZATIONS = ("channel", "joint", None)


# --------------------------------------------------------------------------- metadata helpers
def read_split_ids(root: Path, split: str) -> list[str]:
    """Patient IDs from ``train_test_splits.csv`` for ``split`` in {'train', 'test', 'all'}."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    train, test = [], []
    with open(root / "train_test_splits.csv", newline="") as f:
        for row in csv.DictReader(f):
            if row["train_split"]:
                train.append(row["train_split"].strip())
            if row["test_split"]:
                test.append(row["test_split"].strip())
    return {"train": train, "test": test, "all": train + test}[split]


def read_quality_scores(root: Path) -> dict[str, dict[str, Any]]:
    """Per-patient quality scores of the preliminary automatic segmentations."""
    path = root / "preliminary_automatic_segmentations_quality_scores.csv"
    if not path.exists():
        return {}
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            pid = row.pop("patient_id")
            out[pid] = {
                f"auto_{k}": (_to_float(v) if k in {"dice", "iou", "hd95", "msd"} else v)
                for k, v in row.items()
            }
    return out


def read_patient_info(root: Path, pid: str) -> dict[str, Any]:
    """Flattened metadata from ``patient_info_files/<pid>.json``.

    Returns flat keys (age, menopausal_status, breast_density, pcr, tumor_subtype, bilateral,
    dataset, site, scanner_manufacturer, scanner_model, field_strength, echo_time,
    repetition_time) plus ``breast_bbox`` as ((a0_min, a0_max), (a1_min, a1_max), (a2_min, a2_max))
    in array-axis order, inclusive.
    """
    with open(root / "patient_info_files" / f"{pid}.json") as f:
        info = json.load(f)
    lesion = dict(info.get("primary_lesion", {}))
    coords = lesion.pop("breast_coordinates", None)
    meta: dict[str, Any] = {"patient_id": pid}
    meta.update(info.get("clinical_data", {}))
    meta.update(lesion)
    meta.update(info.get("imaging_data", {}))
    meta = {k: (None if v == "" else v) for k, v in meta.items()}
    meta["breast_bbox"] = (
        (
            (coords["z_min"], coords["z_max"]),
            (coords["y_min"], coords["y_max"]),
            (coords["x_min"], coords["x_max"]),
        )
        if coords
        else None
    )
    return meta


def _to_float(v: str) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- image helpers
def load_nifti(path: Path) -> tuple[np.ndarray, tuple[float, ...]]:
    img = nib.load(str(path))
    return np.asarray(img.dataobj, dtype=np.float32), tuple(float(s) for s in img.header.get_zooms()[:3])


def normalize(image: np.ndarray, mode: str | None, eps: float = 1e-8) -> np.ndarray:
    """Z-score normalise a (C, ...) image.

    'channel': each phase independently (nnU-Net style).
    'joint':   one mean/std over all phases, preserving relative contrast enhancement.
    """
    if mode is None:
        return image
    if mode == "channel":
        axes = tuple(range(1, image.ndim))
        mean = image.mean(axis=axes, keepdims=True)
        std = image.std(axis=axes, keepdims=True)
    elif mode == "joint":
        mean, std = image.mean(), image.std()
    else:
        raise ValueError(f"normalization must be one of {NORMALIZATIONS}, got {mode!r}")
    return (image - mean) / (std + eps)


def crop_to_bbox(arr: np.ndarray, bbox, margin: int = 0) -> np.ndarray:
    """Crop the last three axes of ``arr`` to an inclusive bbox, clipped to the array bounds."""
    shape = arr.shape[-3:]
    sl = tuple(
        slice(max(lo - margin, 0), min(hi + 1 + margin, n)) for (lo, hi), n in zip(bbox, shape)
    )
    return arr[(..., *sl)]


# --------------------------------------------------------------------------- dataset
class MamaMiaDataset(Dataset):
    """MAMA-MIA DCE-MRI volumes with tumour masks and per-patient metadata.

    Each item is a dict:
        image    float32 tensor (C, D0, D1, D2), one channel per requested phase
        label    float32 tensor (1, D0, D1, D2) binary mask (absent if label_source is None)
        spacing  tuple of voxel sizes in mm, matching the array axes
        meta     dict of clinical / acquisition metadata (site, scanner, field_strength, ...)

    Args:
        root: dataset root directory.
        split: 'train', 'test' or 'all' (from train_test_splits.csv).
        phases: DCE phase indices to stack as channels (0 = pre-contrast).
        label_source: 'expert', 'automatic' or None (no labels).
        normalization: 'channel', 'joint' or None. See :func:`normalize`.
        crop_to_breast: crop to the breast bounding box from the patient info file.
        crop_margin: voxels of margin added around the breast bounding box.
        patient_ids: explicit list of patient IDs (overrides ``split``).
        filter_fn: keep only patients for which ``filter_fn(meta)`` is True, e.g.
            ``lambda m: m["dataset"] == "DUKE"`` or ``lambda m: m["field_strength"] == 3.0``.
        transform: callable applied to the sample dict (numpy arrays) before tensor conversion.
        include_quality_scores: add automatic-segmentation quality scores to ``meta``.
    """

    def __init__(
        self,
        root: str | os.PathLike = DEFAULT_ROOT,
        split: str = "train",
        phases: Sequence[int] = (0, 1, 2),
        label_source: str | None = "expert",
        normalization: str | None = "channel",
        crop_to_breast: bool = False,
        crop_margin: int = 0,
        patient_ids: Iterable[str] | None = None,
        filter_fn: Callable[[dict[str, Any]], bool] | None = None,
        transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        include_quality_scores: bool = True,
    ):
        if label_source not in LABEL_SOURCES:
            raise ValueError(f"label_source must be one of {LABEL_SOURCES}, got {label_source!r}")
        if normalization not in NORMALIZATIONS:
            raise ValueError(f"normalization must be one of {NORMALIZATIONS}, got {normalization!r}")
        if not phases:
            raise ValueError("phases must be non-empty")

        self.root = Path(root).expanduser()
        self.split = split
        self.phases = tuple(phases)
        self.label_source = label_source
        self.normalization = normalization
        self.crop_to_breast = crop_to_breast
        self.crop_margin = crop_margin
        self.transform = transform

        ids = list(patient_ids) if patient_ids is not None else read_split_ids(self.root, split)
        quality = read_quality_scores(self.root) if include_quality_scores else {}

        self.patient_ids: list[str] = []
        self.metadata: dict[str, dict[str, Any]] = {}
        self.skipped: dict[str, str] = {}
        for pid in ids:
            reason = self._missing_files(pid)
            if reason:
                self.skipped[pid] = reason
                continue
            meta = read_patient_info(self.root, pid)
            meta.update(quality.get(pid, {}))
            if filter_fn is not None and not filter_fn(meta):
                continue
            self.patient_ids.append(pid)
            self.metadata[pid] = meta

    def _image_path(self, pid: str, phase: int) -> Path:
        return self.root / "images" / pid / f"{pid}_{phase:04d}.nii.gz"

    def _label_path(self, pid: str) -> Path:
        return self.root / "segmentations" / self.label_source / f"{pid}.nii.gz"

    def _missing_files(self, pid: str) -> str | None:
        if not (self.root / "patient_info_files" / f"{pid}.json").exists():
            return "missing patient info"
        missing = [p for p in self.phases if not self._image_path(pid, p).exists()]
        if missing:
            return f"missing phases {missing}"
        if self.label_source and not self._label_path(pid).exists():
            return f"missing {self.label_source} segmentation"
        return None

    def __len__(self) -> int:
        return len(self.patient_ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        pid = self.patient_ids[idx]
        meta = self.metadata[pid]

        volumes, spacing = [], None
        for p in self.phases:
            vol, sp = load_nifti(self._image_path(pid, p))
            if volumes and vol.shape != volumes[0].shape:
                raise RuntimeError(f"{pid}: phase {p} shape {vol.shape} != {volumes[0].shape}")
            volumes.append(vol)
            spacing = spacing or sp
        image = np.stack(volumes)

        label = None
        if self.label_source:
            label, _ = load_nifti(self._label_path(pid))
            label = (label > 0.5).astype(np.float32)[None]

        if self.crop_to_breast and meta["breast_bbox"] is not None:
            image = crop_to_bbox(image, meta["breast_bbox"], self.crop_margin)
            if label is not None:
                label = crop_to_bbox(label, meta["breast_bbox"], self.crop_margin)

        # Normalise after cropping so statistics come from the region actually fed to the model.
        image = normalize(image, self.normalization)

        sample: dict[str, Any] = {"image": image, "spacing": spacing, "meta": meta}
        if label is not None:
            sample["label"] = label
        if self.transform is not None:
            sample = self.transform(sample)

        for key in ("image", "label"):
            if key in sample and isinstance(sample[key], np.ndarray):
                sample[key] = torch.from_numpy(np.ascontiguousarray(sample[key]))
        return sample

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(split={self.split!r}, n={len(self)}, phases={self.phases}, "
            f"label_source={self.label_source!r}, skipped={len(self.skipped)})"
        )


# --------------------------------------------------------------------------- loader
def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack tensors when shapes match, otherwise keep lists; metadata stays a list of dicts."""
    out: dict[str, Any] = {}
    for key in batch[0]:
        values = [b[key] for b in batch]
        if isinstance(values[0], torch.Tensor) and all(v.shape == values[0].shape for v in values):
            out[key] = torch.stack(values)
        else:
            out[key] = values
    return out


def get_dataloader(
    split: str = "train",
    batch_size: int = 1,
    shuffle: bool | None = None,
    num_workers: int = 4,
    root: str | os.PathLike = DEFAULT_ROOT,
    **dataset_kwargs,
) -> DataLoader:
    """Build a DataLoader over :class:`MamaMiaDataset`. Extra kwargs go to the dataset."""
    dataset = MamaMiaDataset(root=root, split=split, **dataset_kwargs)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train") if shuffle is None else shuffle,
        num_workers=num_workers,
        collate_fn=collate,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )


if __name__ == "__main__":
    for split in ("train", "test"):
        ds = MamaMiaDataset(split=split)
        print(ds)
        if ds.skipped:
            print("  skipped:", ds.skipped)
    loader = get_dataloader("train", num_workers=0, crop_to_breast=True)
    batch = next(iter(loader))
    m = batch["meta"][0]
    print(m["patient_id"], m["dataset"], m["scanner_model"], tuple(batch["image"].shape),
          tuple(batch["label"].shape), batch["spacing"][0], "tumour voxels:", int(batch["label"].sum()))
