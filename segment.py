"""Train two non-nnU-Net segmenters (MONAI SegResNet, SwinUNETR) and produce out-of-fold masks.

    python segment.py preprocess                      # crop + resample + normalise, all cases
    python segment.py speed --model segresnet         # measure iterations / s (short trial)
    python segment.py train --model segresnet --fold 0 [--epochs E]
    python segment.py train-all --epochs-segresnet E1 --epochs-swinunetr E2   # 10 runs, resumable
    python segment.py predict --model segresnet       # masks for every case
    python segment.py review                          # Dice vs expert, review package

Design (see docs/experiments/08_segmenters.md):
- Trained on ISPY2 only (expert masks), 5-fold CV by patient (KFold, seed 0; SwinUNETR: fold 0 only). Every ISPY2 mask
  comes from the fold model that did not see that patient. DUKE, ISPY1 and NACT are predicted
  by the mean softmax of the 5 fold models (they never saw any of these sites).
- Input: DCE phases 0, 1, 2 cropped to the breast bounding box of the patient JSON (+ margin),
  resampled to 1.0 x 1.0 x 2.0 mm (array axes), z-scored per channel.
- Output masks are mapped back to the original image grid and saved as NIfTI (uint8) with the
  original affine: outputs/segment/<model>/masks/<PID>.nii.gz.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from config import DATABASE, OUTPUT_DIR
from data import load_nifti, normalize, read_patient_info

ROOT = Path(DATABASE).expanduser()
OUT_DIR = OUTPUT_DIR / "segment"
PRE_DIR = OUT_DIR / "preprocessed"
REVIEW_DIR = OUT_DIR / "review"
PHASES = (0, 1, 2)
TARGET_SPACING = (1.0, 1.0, 2.0)       # mm, array axes 0, 1, 2
CROP_MARGIN = 10                        # voxels in the original grid
PATCH = (128, 128, 64)
TRAIN_SITE = "ISPY2"
N_FOLDS, FOLD_SEED = 5, 0
ITERS_PER_EPOCH = 250
BATCH = 2
MODELS = ("segresnet", "swinunetr")
LR = {"segresnet": 2e-4, "swinunetr": 1e-4}


# --------------------------------------------------------------------------- geometry
def crop_slices(pid: str, shape: tuple[int, ...]) -> tuple[slice, ...]:
    bb = read_patient_info(ROOT, pid)["breast_bbox"]
    if bb is None:
        return tuple(slice(0, n) for n in shape)
    return tuple(slice(max(lo - CROP_MARGIN, 0), min(hi + 1 + CROP_MARGIN, n)) for (lo, hi), n in zip(bb, shape))


def resampled_size(shape, spacing) -> tuple[int, int, int]:
    return tuple(max(1, int(round(n * s / t))) for n, s, t in zip(shape, spacing, TARGET_SPACING))


def resize(arr: np.ndarray, size, mode: str = "trilinear") -> np.ndarray:
    """(C, X, Y, Z) or (X, Y, Z) -> exact target size."""
    t = torch.as_tensor(arr, dtype=torch.float32)
    squeeze = t.ndim == 3
    t = t[None, None] if squeeze else t[None]
    t = F.interpolate(t, size=tuple(size), mode=mode, align_corners=False)
    return (t[0, 0] if squeeze else t[0]).numpy()


# --------------------------------------------------------------------------- preprocessing
def case_ids() -> pd.DataFrame:
    rows = []
    for d in sorted(p for p in (ROOT / "images").iterdir() if p.is_dir()):
        pid = d.name
        ok = all((d / f"{pid}_{p:04d}.nii.gz").exists() for p in PHASES)
        rows.append({"patient_id": pid, "site": pid.split("_")[0], "has_phases": ok})
    return pd.DataFrame(rows)


def preprocess_case(pid: str) -> dict:
    out = PRE_DIR / pid
    if (out / "meta.json").exists():
        return json.loads((out / "meta.json").read_text())
    vols, spacing = [], None
    for p in PHASES:
        v, sp = load_nifti(ROOT / "images" / pid / f"{pid}_{p:04d}.nii.gz")
        vols.append(v)
        spacing = spacing or sp
    image = np.stack(vols)
    label, _ = load_nifti(ROOT / "segmentations" / "expert" / f"{pid}.nii.gz")
    sl = crop_slices(pid, image.shape[1:])
    image, label = image[(slice(None), *sl)], (label > 0.5)[sl].astype(np.float32)
    size = resampled_size(image.shape[1:], spacing)
    image = normalize(resize(image, size), "channel").astype(np.float16)
    label = (resize(label, size) > 0.5).astype(np.uint8)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "image.npy", image)
    np.save(out / "label.npy", label)
    meta = {"patient_id": pid, "original_shape": list(vols[0].shape), "spacing": list(spacing),
            "crop": [[s.start, s.stop] for s in sl], "resampled_shape": list(size),
            "label_voxels": int(label.sum())}
    (out / "meta.json").write_text(json.dumps(meta))
    return meta


def make_folds(cases: pd.DataFrame) -> dict[str, int]:
    from sklearn.model_selection import KFold

    ids = sorted(cases[(cases.site == TRAIN_SITE) & cases.has_phases].patient_id)
    folds = {}
    for k, (_, val) in enumerate(KFold(N_FOLDS, shuffle=True, random_state=FOLD_SEED).split(ids)):
        for i in val:
            folds[ids[i]] = k
    return folds


def cmd_preprocess(workers: int) -> None:
    cases = case_ids()
    todo = cases[cases.has_phases].patient_id.tolist()
    print(f"Cases: {len(cases)}; with phases {PHASES}: {len(todo)}; skipped: "
          f"{cases[~cases.has_phases].patient_id.tolist()}")
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        metas = list(ex.map(preprocess_case, todo, chunksize=4))
    folds = make_folds(cases)
    (OUT_DIR / "folds.json").write_text(json.dumps(folds, indent=0))
    pd.DataFrame(metas).to_csv(OUT_DIR / "preprocessed_index.csv", index=False)
    print(f"Preprocessed {len(metas)} cases in {time.perf_counter() - t0:.0f} s; "
          f"{TRAIN_SITE} folds: {pd.Series(folds).value_counts().sort_index().to_dict()}")


# --------------------------------------------------------------------------- model / data
def build_model(name: str) -> torch.nn.Module:
    from monai.networks.nets import SegResNet, SwinUNETR

    if name == "segresnet":
        return SegResNet(spatial_dims=3, in_channels=len(PHASES), out_channels=2, init_filters=16,
                         blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1), dropout_prob=0.1)
    if name == "swinunetr":
        return SwinUNETR(in_channels=len(PHASES), out_channels=2, feature_size=24, spatial_dims=3,
                         use_checkpoint=True)
    raise ValueError(name)


def load_case(d: dict) -> dict:
    return {"image": np.load(d["image"]).astype(np.float32), "label": np.load(d["label"])[None].astype(np.float32)}


def train_transforms():
    from monai import transforms as T

    return T.Compose([
        T.Lambda(load_case),
        T.SpatialPadd(keys=["image", "label"], spatial_size=PATCH),
        T.RandCropByPosNegLabeld(keys=["image", "label"], label_key="label", spatial_size=PATCH, pos=2, neg=1,
                                 num_samples=2),
        T.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        T.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
        T.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
        T.RandScaleIntensityd(keys="image", factors=0.1, prob=0.5),
        T.RandShiftIntensityd(keys="image", offsets=0.1, prob=0.5),
        T.EnsureTyped(keys=["image", "label"], track_meta=False),
    ])


def fold_lists(fold: int) -> tuple[list[dict], list[str]]:
    folds = json.loads((OUT_DIR / "folds.json").read_text())
    train = [pid for pid, k in folds.items() if k != fold]
    val = [pid for pid, k in folds.items() if k == fold]
    items = [{"image": str(PRE_DIR / p / "image.npy"), "label": str(PRE_DIR / p / "label.npy")} for p in train]
    return items, val


def infer_case(models: list[torch.nn.Module], pid: str, device) -> np.ndarray:
    """Mean softmax foreground probability over the given models, on the resampled grid."""
    from monai.inferers import sliding_window_inference

    img = torch.as_tensor(np.load(PRE_DIR / pid / "image.npy").astype(np.float32))[None].to(device)
    prob = None
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for m in models:
            p = torch.softmax(sliding_window_inference(img, PATCH, 4, m, overlap=0.5, mode="gaussian").float(), 1)[0, 1]
            prob = p if prob is None else prob + p
    return (prob / len(models)).float().cpu().numpy()


def dice_np(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2 * (a & b).sum() / s)


def run_dir(model: str, fold: int) -> Path:
    return OUT_DIR / model / f"fold{fold}"


def train(model_name: str, fold: int, epochs: int, val_cases: int = 25, val_every: int = 10,
          max_iters: int | None = None) -> dict:
    from monai.data import DataLoader, Dataset
    from monai.losses import DiceCELoss

    torch.manual_seed(fold)
    device = torch.device("cuda")
    rd = run_dir(model_name, fold)
    rd.mkdir(parents=True, exist_ok=True)
    items, val = fold_lists(fold)
    loader = DataLoader(Dataset(items, transform=train_transforms()), batch_size=BATCH, shuffle=True, num_workers=10,
                        persistent_workers=True, drop_last=True)
    model = build_model(model_name).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR[model_name], weight_decay=1e-5)
    total = epochs * ITERS_PER_EPOCH if max_iters is None else max_iters
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR[model_name], total_steps=total, pct_start=0.05)
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
    log, it, t0 = [], 0, time.perf_counter()
    rng = np.random.default_rng(fold)
    val_subset = sorted(rng.choice(val, size=min(val_cases, len(val)), replace=False).tolist())
    model.train()
    while it < total:
        losses = []
        for batch in loader:
            x, y = batch["image"].to(device, non_blocking=True), batch["label"].to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = loss_fn(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
            opt.step()
            sched.step()
            losses.append(float(loss))
            it += 1
            if it % ITERS_PER_EPOCH == 0 or it >= total:
                epoch = math.ceil(it / ITERS_PER_EPOCH)
                row = {"epoch": epoch, "iteration": it, "train_loss": float(np.mean(losses)),
                       "lr": sched.get_last_lr()[0], "elapsed_s": time.perf_counter() - t0, "val_dice_subset": math.nan}
                losses = []
                if epoch % val_every == 0 or it >= total:
                    model.eval()
                    row["val_dice_subset"] = float(np.mean([
                        dice_np(infer_case([model], p, device) > 0.5, np.load(PRE_DIR / p / "label.npy"))
                        for p in val_subset]))
                    model.train()
                log.append(row)
                pd.DataFrame(log).to_csv(rd / "train_log.csv", index=False)
                print(f"[{model_name} fold {fold}] epoch {epoch} it {it}/{total} loss {row['train_loss']:.4f} "
                      f"val dice {row['val_dice_subset']:.3f} ({row['elapsed_s'] / 60:.1f} min)", flush=True)
            if it >= total:
                break
    torch.save(model.state_dict(), rd / "model.pt")
    info = {"model": model_name, "fold": fold, "epochs": epochs, "iterations": total, "train_cases": len(items),
            "val_cases": len(val), "minutes": (time.perf_counter() - t0) / 60, "final_val_dice_subset": log[-1]["val_dice_subset"]}
    (rd / "done.json").write_text(json.dumps(info, indent=2))
    return info


def cmd_speed(model_name: str, iters: int) -> None:
    rd = OUT_DIR / "speed"
    t0 = time.perf_counter()
    info = train(model_name, fold=0, epochs=1, val_cases=3, val_every=10 ** 9, max_iters=iters)
    dt = time.perf_counter() - t0
    print(f"{model_name}: {iters} iterations in {dt:.0f} s -> {iters / dt:.2f} it/s, "
          f"{ITERS_PER_EPOCH / (iters / dt) / 60:.2f} min per epoch of {ITERS_PER_EPOCH} iterations; "
          f"peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")
    rd.mkdir(parents=True, exist_ok=True)
    (rd / f"{model_name}.json").write_text(json.dumps({"iters": iters, "seconds": dt, **info}, indent=2))
    for f in ("model.pt", "done.json"):  # a speed trial is not a trained fold
        (run_dir(model_name, 0) / f).unlink(missing_ok=True)


def cmd_train_all(epochs: dict[str, int]) -> None:
    for model_name in MODELS:
        for fold in range(N_FOLDS):
            if (run_dir(model_name, fold) / "done.json").exists():
                print(f"[{model_name} fold {fold}] done, skipping")
                continue
            # Each fold in a fresh process: after five SegResNet folds in one process the GPU
            # memory was fragmented and SwinUNETR fold 0 ran out of memory (2026-12-16).
            # (PYTORCH_CUDA_ALLOC_CONF=expandable_segments crashes here: NVML driver mismatch.)
            cmd = [sys.executable, str(Path(__file__).resolve()), "train", "--model", model_name,
                   "--fold", str(fold), "--epochs", str(epochs[model_name])]
            subprocess.run(cmd, check=True)


# --------------------------------------------------------------------------- prediction
def trained_folds(model_name: str) -> list[int]:
    return [k for k in range(N_FOLDS) if (run_dir(model_name, k) / "done.json").exists()]


def load_fold_models(model_name: str, device) -> dict[int, torch.nn.Module]:
    ms = {}
    for fold in trained_folds(model_name):
        m = build_model(model_name).to(device)
        m.load_state_dict(torch.load(run_dir(model_name, fold) / "model.pt", map_location=device))
        ms[fold] = m.eval()
    return ms


def to_original_grid(prob: np.ndarray, meta: dict) -> np.ndarray:
    crop = [slice(a, b) for a, b in meta["crop"]]
    crop_shape = [b - a for a, b in meta["crop"]]
    full = np.zeros(meta["original_shape"], dtype=np.uint8)
    full[tuple(crop)] = (resize(prob, crop_shape) > 0.5).astype(np.uint8)
    return full


def cmd_predict(model_name: str) -> None:
    device = torch.device("cuda")
    models = load_fold_models(model_name, device)
    folds = json.loads((OUT_DIR / "folds.json").read_text())
    index = pd.read_csv(OUT_DIR / "preprocessed_index.csv")
    mask_dir = OUT_DIR / model_name / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    # SwinUNETR was trained on fold 0 only (time): ISPY2 patients of untrained folds get no mask,
    # and the other sites are predicted by the mean of whatever fold models exist.
    ens = f"{len(models)}-fold ensemble" if len(models) > 1 else f"fold {next(iter(models))} model"
    print(f"{model_name}: trained folds {sorted(models)}")
    rows, t0 = [], time.perf_counter()
    for i, pid in enumerate(index.patient_id):
        if pid in folds and folds[pid] not in models:
            continue
        meta = json.loads((PRE_DIR / pid / "meta.json").read_text())
        use = [models[folds[pid]]] if pid in folds else list(models.values())
        mask = to_original_grid(infer_case(use, pid, device), meta)
        ref = nib.load(str(ROOT / "images" / pid / f"{pid}_0000.nii.gz"))
        hdr = ref.header.copy()
        hdr.set_data_dtype(np.uint8)
        nib.save(nib.Nifti1Image(mask, ref.affine, hdr), str(mask_dir / f"{pid}.nii.gz"))
        rows.append({"patient_id": pid, "predicted_by": f"fold {folds[pid]} (out-of-fold)" if pid in folds else ens,
                     "mask_voxels": int(mask.sum())})
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(index)} ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)
    pd.DataFrame(rows).to_csv(OUT_DIR / model_name / "predictions.csv", index=False)
    print(f"{model_name}: {len(rows)} masks -> {mask_dir} in {(time.perf_counter() - t0) / 60:.1f} min")


# --------------------------------------------------------------------------- review
def _case_dice(args) -> dict:
    from check import dice_score, load_mask

    pid, model_name = args
    e = load_mask(ROOT / "segmentations" / "expert" / f"{pid}.nii.gz")
    a = load_mask(OUT_DIR / model_name / "masks" / f"{pid}.nii.gz")
    return {"patient_id": pid, "model": model_name, "dice": dice_score(a, e), "mask_voxels": int(a.sum()),
            "expert_voxels": int(e.sum())}


def cmd_review(workers: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from labels import RED, autosize, write_sheet

    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    index = pd.read_csv(OUT_DIR / "preprocessed_index.csv")
    folds = json.loads((OUT_DIR / "folds.json").read_text())
    models_done = [m for m in MODELS if (OUT_DIR / m / "predictions.csv").exists()]
    pred = pd.concat([pd.read_csv(OUT_DIR / m / "predictions.csv").assign(model=m) for m in models_done])
    jobs = list(zip(pred.patient_id, pred.model))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        dc = pd.DataFrame(list(ex.map(_case_dice, jobs, chunksize=8)))
    nn = pd.read_csv(OUTPUT_DIR / "dice_scores.csv")[["patient_id", "dice"]].assign(model="nnunet (provided)")
    lab = pd.read_csv(OUTPUT_DIR / "labels" / "labels.csv")[["patient_id", "exclude"]]
    allc = pd.concat([dc, nn[nn.patient_id.isin(index.patient_id)]], ignore_index=True)
    allc = allc.merge(lab, on="patient_id", how="left")
    allc = allc[allc.exclude != 1]
    allc["site"] = allc.patient_id.str.split("_").str[0]
    allc = allc.merge(pred[["patient_id", "model", "predicted_by"]], on=["patient_id", "model"], how="left")
    allc["predicted_by"] = allc.predicted_by.fillna("provided")
    allc["bad (Dice < 0.9)"] = (allc.dice < 0.9).astype(int)
    allc.to_csv(OUT_DIR / "dice_per_case.csv", index=False)

    per_site = allc.groupby(["model", "site"]).dice.agg(
        n="size", mean="mean", median="median", p10=lambda x: x.quantile(0.1),
        bad_rate=lambda x: (x < 0.9).mean(), empty_masks=lambda x: 0).reset_index()
    empties = allc[allc.model != "nnunet (provided)"].assign(e=lambda z: z.mask_voxels == 0).groupby(["model", "site"]).e.sum()
    per_site["empty_masks"] = [int(empties.get((m, s), 0)) for m, s in zip(per_site.model, per_site.site)]
    folds_info = pd.DataFrame([json.loads((run_dir(m, k) / "done.json").read_text()) for m in models_done for k in trained_folds(m)])
    oof = allc[allc.patient_id.isin(folds)].assign(fold=lambda z: z.patient_id.map(folds))
    fold_dice = oof[oof.model != "nnunet (provided)"].groupby(["model", "fold"]).dice.agg(["size", "mean", "median"]).reset_index()
    folds_info = folds_info.merge(fold_dice.rename(columns={"size": "oof_cases", "mean": "oof_mean_dice",
                                                            "median": "oof_median_dice"}), on=["model", "fold"])
    logs = pd.concat([pd.read_csv(run_dir(m, k) / "train_log.csv").assign(model=m, fold=k)
                      for m in models_done for k in trained_folds(m)], ignore_index=True)

    files: list[Path] = []
    xlsx = REVIEW_DIR / "segment_review.xlsx"
    summary = per_site.pivot(index="site", columns="model", values="mean").round(3).reset_index()
    with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
        write_sheet(w, "summary", summary, title="Mean Dice vs expert per site (ISPY2 = out-of-fold only; see per_site n and per_case predicted_by)")
        write_sheet(w, "per_site", per_site.round(4), [(per_site.empty_masks > 0, ["empty_masks"], RED)])
        write_sheet(w, "per_fold", folds_info.round(4))
        write_sheet(w, "training_log", logs.round(5))
        write_sheet(w, "per_case", allc.round(4).rename(columns={"dice": "Dice vs expert (0-1)"}))
        autosize(w)
    files.append(xlsx)

    sites = ["ISPY2", "DUKE", "ISPY1", "NACT"]
    models = ["nnunet (provided)", *models_done]
    colors = {"nnunet (provided)": "#7f7f7f", "segresnet": "#1f77b4", "swinunetr": "#d62728"}
    fig, ax = plt.subplots(figsize=(10, 5))
    w_ = 0.26
    for i, m in enumerate(models):
        data = [allc[(allc.model == m) & (allc.site == s)].dice.to_numpy() for s in sites]
        bp = ax.boxplot(data, positions=np.arange(len(sites)) + (i - 1) * w_, widths=w_ * 0.85, patch_artist=True,
                        flierprops={"markersize": 2})
        for b in bp["boxes"]:
            b.set_facecolor(colors[m])
            b.set_alpha(0.55)
        ax.plot([], [], "s", color=colors[m], label=m)
    ax.axhline(0.9, color="k", ls="--", lw=1, label="Dice = 0.9 (bad-mask cutoff)")
    n = allc.groupby(["site", "model"]).size()
    ax.set_xticks(np.arange(len(sites)), [f"{s}\n(n=" + "/".join(str(n.get((s, m), 0)) for m in models) + ")"
                                          for s in sites])
    ax.set(ylabel="Dice vs expert mask (0-1)", ylim=(0, 1.02),
           title="Automatic masks by segmenter (ISPY2: out-of-fold only; DUKE / ISPY1 / NACT: never seen in training)\n"
                 "n per site = " + " / ".join(models))
    ax.title.set_fontsize(10)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(REVIEW_DIR / "dice_by_site.png", dpi=150)
    plt.close(fig)
    files.append(REVIEW_DIR / "dice_by_site.png")

    fig, axes = plt.subplots(1, len(models_done), figsize=(6 * len(models_done), 4.5), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, m in zip(axes, models_done):
        for k in trained_folds(m):
            lg = logs[(logs.model == m) & (logs.fold == k)]
            c = f"C{k}"  # same colour for a fold's loss and val Dice
            ax.plot(lg.epoch, lg.train_loss, lw=1, color=c, label=f"fold {k}")
            v = lg.dropna(subset=["val_dice_subset"])
            ax.plot(v.epoch, v.val_dice_subset, "o--", ms=3, lw=1, color=c)
        ax.set(title=f"{m}: train loss (solid) and val Dice on 25 val cases (dashed)", xlabel="epoch (250 iterations)",
               ylim=(0, 1.05))
        ax.title.set_fontsize(9)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("Dice-CE loss / Dice")
    fig.tight_layout()
    fig.savefig(REVIEW_DIR / "training_curves.png", dpi=150)
    plt.close(fig)
    files.append(REVIEW_DIR / "training_curves.png")

    piv = allc.pivot_table(index=["patient_id", "site"], columns="model", values="dice").reset_index()
    fig, axes = plt.subplots(1, len(models_done), figsize=(5.5 * len(models_done), 5), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, m in zip(axes, models_done):
        for s in sites:
            g = piv[piv.site == s].dropna(subset=[m])
            ax.scatter(g["nnunet (provided)"], g[m], s=6, alpha=0.5, label=f"{s} (n={len(g)})")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set(xlabel="Dice of provided nnU-Net mask", title=f"{m} vs provided nnU-Net, per case",
               xlim=(0, 1), ylim=(0, 1))
        ax.legend(fontsize=7)
    axes[0].set_ylabel("Dice of new mask")
    fig.tight_layout()
    fig.savefig(REVIEW_DIR / "dice_vs_nnunet.png", dpi=150)
    plt.close(fig)
    files.append(REVIEW_DIR / "dice_vs_nnunet.png")

    (REVIEW_DIR / "README.md").write_text(f"""# Segmenter review — segment.py

Two MONAI segmenters (SegResNet, SwinUNETR) trained on ISPY2 expert masks only, 5-fold CV by patient
(KFold, seed {FOLD_SEED}). Input: DCE phases {PHASES}, breast crop (+{CROP_MARGIN} voxels), resampled to
{TARGET_SPACING} mm, z-scored per channel; patch {PATCH}; Dice-CE loss; AdamW + one-cycle LR; bf16.
ISPY2 masks are out-of-fold (the fold model never saw the patient); DUKE / ISPY1 / NACT masks are the
mean softmax of the trained fold models. Trained folds: {", ".join(f"{m} {trained_folds(m)}" for m in models_done)}.
SwinUNETR was trained on fold 0 only (time budget), so it has out-of-fold masks for that fold's
ISPY2 patients only and its other-site masks come from the single fold-0 model. Masks: outputs/segment/<model>/masks/<PID>.nii.gz (original grid).
Excluded cases (exclude == 1) are dropped from the tables.

| File | How it was made | What to check |
|---|---|---|
| segment_review.xlsx / summary | Mean Dice vs expert per site and segmenter, incl. the provided nnU-Net masks | New segmenters are in a usable range; how they compare per site |
| segment_review.xlsx / per_site | n, mean, median, P10 Dice, bad rate (Dice < 0.9), empty masks | Red = empty masks (missed tumour) |
| segment_review.xlsx / per_fold | Training settings, minutes, val Dice subset, out-of-fold Dice per fold | Folds similar (no broken run) |
| segment_review.xlsx / training_log | Loss, LR and val Dice per epoch | Converged, no divergence |
| segment_review.xlsx / per_case | Dice per case and segmenter, how each mask was predicted | Spot checks |
| dice_by_site.png | Dice per site, three segmenters | Shift: drop from ISPY2 to the other sites |
| training_curves.png | Loss and val Dice over epochs per fold | Converged |
| dice_vs_nnunet.png | Per-case Dice, new vs provided nnU-Net | Whether failures agree across segmenters |
""")
    files.append(REVIEW_DIR / "README.md")
    print(per_site.round(3).to_string(index=False))
    print(folds_info[["model", "fold", "epochs", "minutes", "final_val_dice_subset", "oof_cases", "oof_mean_dice"]].round(3).to_string(index=False))
    print("\nReview files:")
    for f in files:
        print(f"  {f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("preprocess")
    p.add_argument("--workers", type=int, default=12)
    p = sub.add_parser("speed")
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--iters", type=int, default=150)
    p = sub.add_parser("train")
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--epochs", type=int, required=True)
    p = sub.add_parser("train-all")
    p.add_argument("--epochs-segresnet", type=int, required=True)
    p.add_argument("--epochs-swinunetr", type=int, required=True)
    p = sub.add_parser("predict")
    p.add_argument("--model", choices=MODELS, required=True)
    p = sub.add_parser("review")
    p.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    if a.cmd == "preprocess":
        cmd_preprocess(a.workers)
    elif a.cmd == "speed":
        cmd_speed(a.model, a.iters)
    elif a.cmd == "train":
        train(a.model, a.fold, a.epochs)
    elif a.cmd == "train-all":
        cmd_train_all({"segresnet": a.epochs_segresnet, "swinunetr": a.epochs_swinunetr})
    elif a.cmd == "predict":
        cmd_predict(a.model)
    elif a.cmd == "review":
        cmd_review(a.workers)


if __name__ == "__main__":
    main()
