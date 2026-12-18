"""Build three "bad mask" label rules for every MAMA-MIA case, plus a review package.

    python labels.py [--dice-cutoff 0.9] [--hd95-cutoff-mm 5] [--rad-rule needs_correction]
                     [--rad-combine either] [--workers 8] [--seed 0]

Notation: A = automatic mask, E = expert mask.
  1. Dice rule:  bad_dice = Dice(A, E) < dice_cutoff        (Dice from outputs/dice_scores.csv)
  2. HD95 rule:  bad_hd95 = HD95(A, E) > hd95_cutoff_mm     (computed here from the mask files)
       HD95 = max(P95_{a in dA} d(a, dE), P95_{e in dE} d(e, dA)), d = Euclidean distance in mm
       with the voxel spacing, dA/dE = boundary voxels. A empty and E not -> HD95 NaN, bad_hd95 = 1.
  3. Radiologist rule from preliminary_automatic_segmentations_quality_scores.csv:
       needs_correction (nc): rater says bad if rating != Good
       poor_missed      (pm): rater says bad if rating in {Poor, Missed}
     All 8 variants are stored (bad_rad_{nc,pm}_{r1,r2,either,both}); bad_rad_r1/r2/either/both
     and bad_rad follow --rad-rule / --rad-combine (default needs_correction + either).

DUKE_681 and DUKE_847 get exclude = 1 (see CLAUDE.md); all summaries and figures use the
remaining cases, and per-case tables keep them for reference.

Outputs:
  outputs/labels/labels.csv
  outputs/labels/review/  labels_review.xlsx, PNG figures, README.md
"""

from __future__ import annotations

import argparse
import math
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from openpyxl.styles import Font, PatternFill  # noqa: E402
from scipy import ndimage  # noqa: E402
from sklearn.metrics import cohen_kappa_score  # noqa: E402

from check import dice_score  # noqa: E402
from config import DATABASE, OUTPUT_DIR  # noqa: E402
from data import load_nifti  # noqa: E402
from plot_bad_cases import AUTO_COLOR, GT_COLOR, plot_case  # noqa: E402

ROOT = Path(DATABASE).expanduser()
QUALITY_CSV = ROOT / "preliminary_automatic_segmentations_quality_scores.csv"
DICE_CSV = OUTPUT_DIR / "dice_scores.csv"
OUT_DIR = OUTPUT_DIR / "labels"
REVIEW_DIR = OUT_DIR / "review"

COLLECTIONS = ["DUKE", "ISPY1", "ISPY2", "NACT"]
RATINGS = ["Good", "Acceptable", "Poor", "Missed"]
RATING_COLORS = {"Good": "#2ca02c", "Acceptable": "#1f77b4", "Poor": "#ff7f0e", "Missed": "#d62728"}
RAD_RULES = {
    "needs_correction": ("nc", lambda r: r != "Good"),
    "poor_missed": ("pm", lambda r: r in {"Poor", "Missed"}),
}
COMBINES = ("r1", "r2", "either", "both")
EXCLUDE = {
    "DUKE_681": "expert and automatic mask files identical (our Dice 1.0) but table Dice 0.11, HD95 29 mm",
    "DUKE_847": "expert and automatic mask files identical (our Dice 1.0) but table Dice 0.00, HD95 105 mm",
}
ALPHAS, DELTAS = (0.05, 0.1, 0.2), (0.05, 0.1)
CALIB_FRACTION = 0.2
DICE_TOL, HD95_TOL_MM = 0.01, 1.0
DPI = 150

RED = PatternFill("solid", fgColor="F4CCCC")
ORANGE = PatternFill("solid", fgColor="FCE5CD")


# --------------------------------------------------------------------------- HD95
def boundary(m: np.ndarray) -> np.ndarray:
    return m & ~ndimage.binary_erosion(m)


def hd95(a: np.ndarray, e: np.ndarray, spacing) -> float:
    """Symmetric 95th-percentile Hausdorff distance (mm) between the boundaries of two masks."""
    if not a.any() and not e.any():
        return 0.0
    if not a.any() or not e.any():
        return math.nan
    # Crop to the union bounding box (+1 voxel); both boundaries lie inside, so distances are exact.
    idx = np.nonzero(a | e)
    crop = tuple(slice(max(i.min() - 1, 0), i.max() + 2) for i in idx)
    a, e = a[crop], e[crop]
    ba, be = boundary(a), boundary(e)
    d_a_to_e = ndimage.distance_transform_edt(~be, sampling=spacing)[ba]
    d_e_to_a = ndimage.distance_transform_edt(~ba, sampling=spacing)[be]
    return float(max(np.percentile(d_a_to_e, 95), np.percentile(d_e_to_a, 95)))


def case_metrics(pid: str, auto_dir: Path | None = None) -> dict:
    """auto_dir: folder of the automatic masks (default: the provided ones; scorers.py passes others)."""
    row = {"patient_id": pid, "hd95": math.nan, "dice_recomputed": math.nan,
           "auto_empty": None, "expert_empty": None, "metric_error": ""}
    try:
        a, spacing = load_nifti((auto_dir or ROOT / "segmentations" / "automatic") / f"{pid}.nii.gz")
        e, spacing_e = load_nifti(ROOT / "segmentations" / "expert" / f"{pid}.nii.gz")
        a, e = a > 0.5, e > 0.5
        if a.shape != e.shape:
            raise ValueError(f"shape mismatch auto {a.shape} vs expert {e.shape}")
        if not np.allclose(spacing, spacing_e, atol=1e-3):
            raise ValueError(f"spacing mismatch auto {spacing} vs expert {spacing_e}")
        row.update(hd95=hd95(a, e, spacing), dice_recomputed=dice_score(a, e),
                   auto_empty=int(not a.any()), expert_empty=int(not e.any()))
    except Exception as ex:  # keep going; reported in the review
        row["metric_error"] = f"{type(ex).__name__}: {ex}"
    return row


# --------------------------------------------------------------------------- labels
def rater_bad(ratings: pd.Series, rule) -> pd.Series:
    return ratings.map(lambda r: math.nan if pd.isna(r) else float(rule(r)))


def combine(b1: pd.Series, b2: pd.Series, how: str) -> pd.Series:
    if how == "r1":
        return b1
    if how == "r2":
        return b2
    s = b1 + b2  # NaN if either rating is missing
    return ((s >= 1) if how == "either" else (s == 2)).astype(float).where(s.notna())


def build_labels(args) -> pd.DataFrame:
    dice = pd.read_csv(DICE_CSV)[["patient_id", "dataset", "dice"]].rename(columns={"dataset": "collection"})
    q = pd.read_csv(QUALITY_CSV).rename(columns={
        "expert_1_qs": "rating_r1", "expert_2_qs": "rating_r2", "dice": "dice_table", "hd95": "hd95_table"})
    for c in ("rating_r1", "rating_r2"):
        q[c] = q[c].str.strip()
        unknown = q[c].notna() & ~q[c].isin(RATINGS)
        if unknown.any():
            print(f"WARNING: {unknown.sum()} unrecognised {c} values set to missing: "
                  f"{sorted(q.loc[unknown, c].unique())}")
            q.loc[unknown, c] = np.nan
    df = dice.merge(q[["patient_id", "rating_r1", "rating_r2", "dice_table", "hd95_table"]],
                    on="patient_id", how="left")
    df["collection"] = df["collection"].fillna(df["patient_id"].str.split("_").str[0])

    print(f"Computing HD95 for {len(df)} cases with {args.workers} workers ...")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        metrics = pd.DataFrame(pool.map(case_metrics, df["patient_id"], chunksize=4))
    df = df.merge(metrics, on="patient_id", how="left")

    df["exclude"] = df["patient_id"].isin(EXCLUDE).astype(int)
    df["exclude_reason"] = df["patient_id"].map(EXCLUDE).fillna("")

    df["bad_dice"] = (df["dice"] < args.dice_cutoff).astype(float).where(df["dice"].notna())
    missed = df["auto_empty"].eq(1) & df["expert_empty"].eq(0)
    df["bad_hd95"] = (df["hd95"] > args.hd95_cutoff_mm).astype(float).where(df["hd95"].notna())
    df.loc[missed, "bad_hd95"] = 1.0

    for rule_name, (short, rule) in RAD_RULES.items():
        b1, b2 = rater_bad(df["rating_r1"], rule), rater_bad(df["rating_r2"], rule)
        for how in COMBINES:
            df[f"bad_rad_{short}_{how}"] = combine(b1, b2, how)
    short = RAD_RULES[args.rad_rule][0]
    for how in COMBINES:
        df[f"bad_rad_{how}"] = df[f"bad_rad_{short}_{how}"]
    df["bad_rad"] = df[f"bad_rad_{short}_{args.rad_combine}"]

    cols = (["patient_id", "collection", "exclude", "exclude_reason", "dice", "dice_table", "hd95",
             "hd95_table", "rating_r1", "rating_r2", "bad_dice", "bad_hd95", "bad_rad_r1", "bad_rad_r2",
             "bad_rad_either", "bad_rad_both", "bad_rad"]
            + [f"bad_rad_{s}_{h}" for s, _ in RAD_RULES.values() for h in COMBINES]
            + ["dice_recomputed", "auto_empty", "expert_empty", "metric_error"])
    df = df[cols]
    for c in [c for c in cols if c.startswith("bad_")] + ["auto_empty", "expert_empty"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    return df


# --------------------------------------------------------------------------- review tables
def rule_names(args) -> dict[str, str]:
    return {
        "bad_dice": f"Dice < {args.dice_cutoff}",
        "bad_hd95": f"HD95 > {args.hd95_cutoff_mm:g} mm",
        "bad_rad": f"Radiologist ({args.rad_rule}, {args.rad_combine})",
    }


def variant_names() -> dict[str, str]:
    return {f"bad_rad_{s}_{h}": f"rad {name.replace('_', '-')}, {h}"
            for name, (s, _) in RAD_RULES.items() for h in COMBINES}


def bad_rate_table(df: pd.DataFrame, rules: dict[str, str]) -> pd.DataFrame:
    rows = []
    for coll in COLLECTIONS + ["ALL"]:
        sub = df if coll == "ALL" else df[df["collection"] == coll]
        row = {"Collection": coll, "Cases (n)": len(sub)}
        for col, name in rules.items():
            known = sub[col].dropna()
            row[f"{name}: bad (n)"] = int(known.sum())
            row[f"{name}: bad (%)"] = round(100 * known.mean(), 1) if len(known) else math.nan
            row[f"{name}: missing label (n)"] = int(sub[col].isna().sum())
        rows.append(row)
    return pd.DataFrame(rows)


def umbrella_table(df: pd.DataFrame, rules: dict[str, str]) -> pd.DataFrame:
    ispy2 = df[df["collection"] == "ISPY2"]
    rows = []
    for col, name in rules.items():
        n_bad = int(ispy2[col].dropna().sum())
        for alpha in ALPHAS:
            for delta in DELTAS:
                n_min = math.ceil(math.log(delta) / math.log(1 - alpha))
                expected = CALIB_FRACTION * n_bad
                rows.append({"Rule": name, "alpha": alpha, "delta": delta, "n_min (bad masks)": n_min,
                             "ISPY2 bad masks (n)": n_bad,
                             f"Expected bad in {CALIB_FRACTION:.0%} ISPY2 calibration split (n)": round(expected, 1),
                             "Enough?": "yes" if expected >= n_min else "NO"})
    return pd.DataFrame(rows)


def agreement_matrix(df: pd.DataFrame, cols: dict[str, str]) -> pd.DataFrame:
    names = list(cols.values())
    out = pd.DataFrame(index=names, columns=names, dtype=float)
    for c1, n1 in cols.items():
        for c2, n2 in cols.items():
            m = df[c1].notna() & df[c2].notna()
            out.loc[n1, n2] = round(100 * (df.loc[m, c1] == df.loc[m, c2]).mean(), 1) if m.any() else math.nan
    return out


def rater_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    both = df.dropna(subset=["rating_r1", "rating_r2"])
    cm = pd.crosstab(both["rating_r1"], both["rating_r2"]).reindex(index=RATINGS, columns=RATINGS, fill_value=0)
    cm.index.name, cm.columns.name = "Rater 1 \\ Rater 2", None
    rows = [
        {"Comparison": "4 categories, unweighted", "n": len(both),
         "Raw agreement (%)": round(100 * (both.rating_r1 == both.rating_r2).mean(), 1),
         "Cohen's kappa": round(cohen_kappa_score(both.rating_r1, both.rating_r2, labels=RATINGS), 3)},
        {"Comparison": "4 categories, quadratic-weighted (ordinal)", "n": len(both), "Raw agreement (%)": math.nan,
         "Cohen's kappa": round(cohen_kappa_score(both.rating_r1, both.rating_r2, labels=RATINGS,
                                                  weights="quadratic"), 3)},
    ]
    for name, (_, rule) in RAD_RULES.items():
        b1, b2 = both.rating_r1.map(rule).astype(int), both.rating_r2.map(rule).astype(int)
        rows.append({"Comparison": f"binary: {name}", "n": len(both),
                     "Raw agreement (%)": round(100 * (b1 == b2).mean(), 1),
                     "Cohen's kappa": round(cohen_kappa_score(b1, b2), 3)})
    return cm, pd.DataFrame(rows)


def metric_check_tables(df: pd.DataFrame, all_df: pd.DataFrame):
    """Ours vs table for Dice and HD95 (included cases), plus per-case mismatches (all cases)."""
    rows = []
    for name, ours, table, tol in (("Dice (0-1)", "dice", "dice_table", DICE_TOL),
                                   ("HD95 (mm)", "hd95", "hd95_table", HD95_TOL_MM)):
        m = df[ours].notna() & df[table].notna()
        diff = df.loc[m, ours] - df.loc[m, table]
        rows.append({"Metric": name, "Cases compared (n)": int(m.sum()),
                     "Pearson r": round(df.loc[m, ours].corr(df.loc[m, table]), 4),
                     "Spearman rho": round(df.loc[m, ours].corr(df.loc[m, table], method="spearman"), 4),
                     "Mean diff ours - table": round(diff.mean(), 4),
                     "Median |diff|": round(diff.abs().median(), 4), "Max |diff|": round(diff.abs().max(), 4),
                     "Tolerance": tol, "Cases above tolerance (n)": int((diff.abs() > tol).sum())})
    summary = pd.DataFrame(rows)

    d_dice = (all_df["dice"] - all_df["dice_table"]).abs()
    d_hd = (all_df["hd95"] - all_df["hd95_table"]).abs()
    mism = all_df[(d_dice > DICE_TOL) | (d_hd > HD95_TOL_MM) | all_df["hd95"].isna()].assign(
        dice_abs_diff=d_dice, hd95_abs_diff=d_hd)
    mism = mism[["patient_id", "collection", "exclude", "dice", "dice_table", "dice_abs_diff", "hd95",
                 "hd95_table", "hd95_abs_diff", "rating_r1", "rating_r2"]].sort_values(
        "hd95_abs_diff", ascending=False)
    return summary, mism


def hd95_zero_tables(all_df: pd.DataFrame):
    t0 = all_df["hd95_table"] == 0
    o0 = all_df["hd95"].abs() < 1e-9
    summary = pd.DataFrame([
        {"Check": "table HD95 = 0 (n)", "Value": int(t0.sum())},
        {"Check": "our HD95 = 0 (n)", "Value": int(o0.sum())},
        {"Check": "both 0 (n)", "Value": int((t0 & o0).sum())},
        {"Check": "table 0, ours not (n)", "Value": int((t0 & ~o0).sum())},
        {"Check": "ours 0, table not (n)", "Value": int((~t0 & o0).sum())},
    ])
    diff = all_df[t0 != o0][["patient_id", "collection", "exclude", "hd95", "hd95_table", "dice",
                             "dice_table", "rating_r1", "rating_r2"]]
    return summary, diff


# --------------------------------------------------------------------------- Excel
def readable(df: pd.DataFrame, args) -> pd.DataFrame:
    names = {
        "patient_id": "Patient ID", "collection": "Collection", "exclude": "Excluded (1 = yes)",
        "exclude_reason": "Exclusion reason", "dice": "Dice ours (0-1)", "dice_table": "Dice table (0-1)",
        "dice_abs_diff": "|Dice ours - table|", "hd95": "HD95 ours (mm)", "hd95_table": "HD95 table (mm)",
        "hd95_abs_diff": "|HD95 ours - table| (mm)", "rating_r1": "Rating rater 1",
        "rating_r2": "Rating rater 2", "dice_recomputed": "Dice recomputed in labels.py (0-1)",
        "auto_empty": "Automatic mask empty (1 = yes)", "expert_empty": "Expert mask empty (1 = yes)",
        "metric_error": "Error computing metrics",
        "bad_rad_r1": f"Bad: rad {args.rad_rule}, r1", "bad_rad_r2": f"Bad: rad {args.rad_rule}, r2",
        "bad_rad_either": f"Bad: rad {args.rad_rule}, either", "bad_rad_both": f"Bad: rad {args.rad_rule}, both",
    }
    names.update({k: f"Bad: {v} (1 = bad)" for k, v in rule_names(args).items()})
    names.update({k: f"Bad: {v} (1 = bad)" for k, v in variant_names().items()})
    return df.rename(columns=names)


def write_sheet(writer, name: str, df: pd.DataFrame, highlights=(), startrow: int = 0, index: bool = False,
                title: str | None = None) -> int:
    """Write df; highlights = [(row_mask, [columns] or None for the whole row, fill)]. Returns next free row."""
    if title:
        startrow += 1
    df.to_excel(writer, sheet_name=name, index=index, startrow=startrow)
    ws = writer.sheets[name]
    if title:
        ws.cell(row=startrow, column=1, value=title).font = Font(bold=True)
    offset = df.index.nlevels if index else 0
    cols = list(df.columns)
    for mask, which, fill in highlights:
        targets = range(1, len(cols) + 1 + offset) if which is None else [cols.index(c) + 1 + offset for c in which]
        for i, flag in enumerate(np.asarray(mask, dtype=bool)):
            if flag:
                for j in targets:
                    ws.cell(row=startrow + 2 + i, column=j).fill = fill
    return startrow + len(df) + 3


def autosize(writer) -> None:
    for ws in writer.book.worksheets:
        for col in ws.columns:
            width = max((len(str(c.value)) for c in col if c.value is not None), default=8)
            ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 60)


# --------------------------------------------------------------------------- figures
def save(fig, name: str, files: list[Path]) -> None:
    path = REVIEW_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    files.append(path)


def fig_bad_rates(df: pd.DataFrame, rules: dict[str, str], title: str, name: str, files, colors=None) -> None:
    counts = {c: int((df["collection"] == c).sum()) for c in COLLECTIONS}
    x = np.arange(len(COLLECTIONS))
    width = 0.8 / len(rules)
    fig, ax = plt.subplots(figsize=(max(8, 1.6 * len(rules) + 6), 4.8))
    for k, (col, label) in enumerate(rules.items()):
        pct = [100 * df.loc[df["collection"] == c, col].dropna().mean() for c in COLLECTIONS]
        bars = ax.bar(x - 0.4 + width * (k + 0.5), pct, width, label=label,
                      color=None if colors is None else colors[k])
        if len(rules) <= 4:
            ax.bar_label(bars, fmt="%.0f", fontsize=8, padding=1)
    ax.set_xticks(x, [f"{c}\n(n={counts[c]})" for c in COLLECTIONS])
    ax.set(ylabel="bad masks (%)", xlabel="collection", ylim=(0, 105),
           title=f"{title} (n = {len(df)} cases, excluded cases removed)")
    ax.legend(fontsize=8, ncol=2 if len(rules) > 4 else 1)
    save(fig, name, files)


def fig_dice_vs_hd95(df: pd.DataFrame, args, files) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ok = df["hd95"].notna()
    for r in RATINGS:
        sel = ok & (df["rating_r1"] == r)
        ax.scatter(df.loc[sel, "dice"], df.loc[sel, "hd95"], s=10, alpha=0.6, color=RATING_COLORS[r],
                   label=f"{r} (n={sel.sum()})")
    ax.axvline(args.dice_cutoff, color="k", ls="--", lw=1)
    ax.axhline(args.hd95_cutoff_mm, color="k", ls=":", lw=1)
    ax.set_yscale("symlog", linthresh=1)
    ax.set(xlabel="Dice (0-1)", ylabel="HD95 (mm, symlog scale)",
           title=f"Dice vs HD95, coloured by rater 1 (n = {ok.sum()}; "
                 f"{(~ok).sum()} without HD95 not shown)\n"
                 f"dashed: Dice = {args.dice_cutoff}, dotted: HD95 = {args.hd95_cutoff_mm:g} mm")
    ax.legend(title="Rater 1 rating", fontsize=8)
    save(fig, "dice_vs_hd95.png", files)


def fig_metrics_by_rating(df: pd.DataFrame, files) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for j, rater in enumerate(("rating_r1", "rating_r2")):
        for i, (metric, label, log) in enumerate((("dice", "Dice (0-1)", False), ("hd95", "HD95 (mm)", True))):
            ax = axes[i][j]
            data = [df.loc[(df[rater] == r) & df[metric].notna(), metric].to_numpy() for r in RATINGS]
            bp = ax.boxplot(data, patch_artist=True, showfliers=True, flierprops={"markersize": 2})
            for patch, r in zip(bp["boxes"], RATINGS):
                patch.set_facecolor(RATING_COLORS[r])
                patch.set_alpha(0.6)
            ax.set_xticks(range(1, 5), [f"{r}\n(n={len(d)})" for r, d in zip(RATINGS, data)])
            if log:
                ax.set_yscale("symlog", linthresh=1)
            ax.set(ylabel=label + (" (symlog)" if log else ""), title=f"{label} by rater {j + 1} rating")
    fig.suptitle(f"Agreement metrics per rating category (n = {len(df)} cases)")
    save(fig, "metrics_by_rating.png", files)


def fig_heatmap(mat: pd.DataFrame, title: str, name: str, files, fmt: str, cmap: str, xlabel: str,
                ylabel: str, cbar_label: str) -> None:
    n = len(mat)
    fig, ax = plt.subplots(figsize=(max(6, 0.9 * n + 3), max(5, 0.8 * n + 2)))
    vals = mat.to_numpy(dtype=float)
    im = ax.imshow(vals, cmap=cmap)
    ax.set_xticks(range(mat.shape[1]), mat.columns, rotation=40, ha="right")
    ax.set_yticks(range(n), mat.index)
    thresh = np.nanmin(vals) + 0.6 * (np.nanmax(vals) - np.nanmin(vals))
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            ax.text(j, i, format(vals[i, j], fmt), ha="center", va="center", fontsize=8,
                    color="white" if vals[i, j] > thresh else "black")
    fig.colorbar(im, ax=ax, label=cbar_label)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    save(fig, name, files)


def fig_umbrella(umb: pd.DataFrame, rules: dict[str, str], n_ispy2: int, files) -> None:
    exp_col = [c for c in umb.columns if c.startswith("Expected")][0]
    expected = umb.groupby("Rule", sort=False)[exp_col].first().reindex(rules.values())
    fig, ax = plt.subplots(figsize=(9, 5))
    max_nmin = umb["n_min (bad masks)"].max()
    bars = ax.bar(expected.index, expected.values,
                  color=["#d62728" if v < max_nmin else "#1f77b4" for v in expected.values], alpha=0.8)
    ax.bar_label(bars, fmt="%.1f", padding=2)
    styles = {0.05: "-", 0.1: "--"}
    colors = {0.05: "#444444", 0.1: "#8c564b", 0.2: "#9467bd"}
    for alpha in ALPHAS:
        for delta in DELTAS:
            n_min = math.ceil(math.log(delta) / math.log(1 - alpha))
            ax.axhline(n_min, color=colors[alpha], ls=styles[delta], lw=1.2)
            ax.text(len(expected) - 0.45, n_min, f" n_min={n_min} (α={alpha}, δ={delta})", va="center",
                    fontsize=7, color=colors[alpha])
    ax.set_xlim(-0.6, len(expected) + 0.9)
    ax.set(ylabel=f"expected bad masks in {CALIB_FRACTION:.0%} ISPY2 calibration split (n)",
           xlabel="label rule",
           title=f"Calibration-size check (ISPY2 n = {n_ispy2}; red bar = below the largest n_min)")
    save(fig, "umbrella_check.png", files)


def fig_metrics_vs_table(df: pd.DataFrame, files) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (ours, table, label, tol, log) in zip(axes, (("dice", "dice_table", "Dice (0-1)", DICE_TOL, False),
                                                        ("hd95", "hd95_table", "HD95 (mm)", HD95_TOL_MM, True))):
        m = df[ours].notna() & df[table].notna()
        off = m & ((df[ours] - df[table]).abs() > tol)
        ax.scatter(df.loc[m & ~off, table], df.loc[m & ~off, ours], s=8, alpha=0.5, color="#1f77b4",
                   label=f"|diff| <= {tol:g} (n={(m & ~off).sum()})")
        ax.scatter(df.loc[off, table], df.loc[off, ours], s=14, color="#d62728",
                   label=f"|diff| > {tol:g} (n={off.sum()})")
        lim = [0, max(df.loc[m, [ours, table]].max().max(), 1)]
        ax.plot(lim, lim, "k--", lw=1)
        if log:
            ax.set_xscale("symlog", linthresh=1)
            ax.set_yscale("symlog", linthresh=1)
        ax.set(xlabel=f"{label}, quality table", ylabel=f"{label}, ours", title=f"{label}: ours vs table (n={m.sum()})")
        ax.legend(fontsize=8)
    save(fig, "metrics_ours_vs_table.png", files)


def fig_disagreements(df: pd.DataFrame, args, files) -> None:
    r1g, r2g = df["rating_r1"] == "Good", df["rating_r2"] == "Good"
    groups = {
        f"Bad by Dice (< {args.dice_cutoff}),\nrated Good by both raters": (df["bad_dice"] == 1) & r1g & r2g,
        "Good by Dice,\nrated Poor/Missed (either rater)": (df["bad_dice"] == 0) & (df["bad_rad_pm_either"] == 1),
        f"Bad by HD95 only (> {args.hd95_cutoff_mm:g} mm;\ngood by Dice and radiologist rule)":
            (df["bad_hd95"] == 1) & (df["bad_dice"] == 0) & (df["bad_rad"] == 0),
    }
    rng = random.Random(args.seed)
    fig, axes = plt.subplots(3, 3, figsize=(12, 13))
    for i, (label, mask) in enumerate(groups.items()):
        mask = mask.fillna(False).astype(bool)
        cand = df[mask]
        picked = rng.sample(list(cand.index), min(3, len(cand)))
        axes[i][0].text(-0.12, 0.5, f"{label}\n(n = {len(cand)})", transform=axes[i][0].transAxes,
                        rotation=90, ha="right", va="center", fontsize=10, fontweight="bold")
        for j in range(3):
            ax = axes[i][j]
            if j >= len(picked):
                ax.set_axis_off()
                ax.text(0.5, 0.5, "no case", ha="center", va="center", transform=ax.transAxes)
                continue
            row = df.loc[picked[j]].to_dict()
            plot_case(ax, ROOT, row, phase=1)
            ax.set_title(ax.get_title() + f"\nHD95 {row['hd95']:.1f} mm · r1 {row['rating_r1']} · "
                         f"r2 {row['rating_r2']}", fontsize=8)
    fig.legend(handles=[Line2D([], [], color=GT_COLOR, lw=2, label="Expert (E)"),
                        Line2D([], [], color=AUTO_COLOR, lw=2, label="Automatic (A)")],
               loc="lower center", ncol=2, frameon=False)
    fig.suptitle(f"Label disagreements: 3 random cases per type (seed {args.seed}), axial slice, "
                 f"first post-contrast", fontsize=12)
    fig.tight_layout(rect=(0.04, 0.03, 1, 0.97))
    path = REVIEW_DIR / "disagreement_examples.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    files.append(path)


# --------------------------------------------------------------------------- README
def write_readme(args, summary: pd.DataFrame, files: list[Path]) -> Path:
    s = dict(zip(summary["Item"], summary["Value"]))
    text = f"""# Label review — labels.py

Run settings: Dice cutoff {args.dice_cutoff}, HD95 cutoff {args.hd95_cutoff_mm:g} mm,
radiologist rule `{args.rad_rule}`, combine `{args.rad_combine}`, seed {args.seed}.
Data: `outputs/labels/labels.csv` (one row per case; `exclude = 1` rows are DUKE_681 and DUKE_847).
All summaries and figures below use the {s.get('Cases used (n)')} non-excluded cases.

## labels_review.xlsx (red cells = failed check)
| Sheet | How it was made | What to check |
|---|---|---|
| summary | Key counts, settings and pass/fail checks | Every row marked CHECK |
| bad_rates | n and % bad per collection for the Dice, HD95 and radiologist rules | Bad rates are plausible; the rules differ by collection the way you expect |
| rad_variants | Same for all 8 radiologist variants (needs_correction / poor_missed x r1 / r2 / either / both) | How much the choice of variant changes the bad rate |
| umbrella_check | n_min = ceil(log(delta) / log(1 - alpha)) vs 0.2 x ISPY2 bad count, per rule | Red rows: the calibration split has too few bad masks for that (alpha, delta) |
| rule_agreement | % of cases where two rules give the same label | Which rules are near-interchangeable and which disagree |
| rater_agreement | r1 vs r2 ratings (counts) + Cohen's kappa (4 categories, weighted, binary rules) | Kappa level; where the two raters disagree |
| hd95_check | Our Dice/HD95 vs the quality table: correlation and differences; per-case mismatches below | Correlation close to 1; red rows are cases beyond tolerance (Dice {DICE_TOL}, HD95 {HD95_TOL_MM:g} mm) |
| hd95_zero_check | Cases where the table's HD95 is 0 vs ours | Red rows: cases where only one of the two is 0 |
| excluded | The excluded cases and why | Reasons still hold |
| per_case | Full labels table with readable column names | Spot-check individual cases; orange = excluded, red = metric mismatch with the table |

## Figures
| File | How it was made | What to check |
|---|---|---|
| bad_rate_by_collection.png | % bad per collection, one bar per main rule | Differences between collections and rules |
| rad_variants_by_collection.png | % bad per collection for all 8 radiologist variants | Sensitivity to the rater rule |
| dice_vs_hd95.png | Dice vs HD95, coloured by rater 1, with both cutoffs | Cases in the off-diagonal quadrants (rules disagree) |
| metrics_by_rating.png | Box plots of Dice and HD95 per rating, one column per rater | Ratings separate Dice/HD95 monotonically (Good > Acceptable > Poor > Missed) |
| rater_confusion.png | Heatmap of r1 vs r2 counts | Systematic shifts (e.g. one rater stricter) |
| rule_agreement.png | Heatmap of pairwise agreement between rules | Low-agreement pairs |
| umbrella_check.png | Expected ISPY2 calibration bad masks per rule vs n_min lines | Bars below the n_min lines you plan to use |
| metrics_ours_vs_table.png | Our Dice/HD95 vs the quality table's | Points off the diagonal (red) |
| disagreement_examples.png | 3 random cases per disagreement type, expert green / automatic red | Whether the masks look like the label says |
"""
    path = REVIEW_DIR / "README.md"
    path.write_text(text)
    files.append(path)
    return path


# --------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dice-cutoff", type=float, default=0.9)
    parser.add_argument("--hd95-cutoff-mm", type=float, default=5.0)
    parser.add_argument("--rad-rule", choices=list(RAD_RULES), default="needs_correction")
    parser.add_argument("--rad-combine", choices=COMBINES, default="either")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0, help="seed for the disagreement examples")
    args = parser.parse_args()
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)

    all_df = build_labels(args)
    all_df.to_csv(OUT_DIR / "labels.csv", index=False)
    df = all_df[all_df["exclude"] == 0].copy()
    rules = rule_names(args)
    variants = variant_names()

    # tables
    bad_rates = bad_rate_table(df, rules)
    rad_var = bad_rate_table(df, variants)
    umb = umbrella_table(df, rules)
    agree_cols = {"bad_dice": rules["bad_dice"], "bad_hd95": rules["bad_hd95"], **variants}
    agree = agreement_matrix(df, agree_cols)
    rater_cm, kappas = rater_tables(df)
    metric_summary, mismatches = metric_check_tables(df, all_df)
    zero_summary, zero_diff = hd95_zero_tables(all_df)
    dice_vs_csv = int(((all_df["dice"] - all_df["dice_recomputed"]).abs() > 1e-6).sum())
    metric_errors = all_df[all_df["metric_error"] != ""]
    missing_r1, missing_r2 = int(all_df["rating_r1"].isna().sum()), int(all_df["rating_r2"].isna().sum())
    n_umb_fail = int((umb["Enough?"] == "NO").sum())
    hd_row = metric_summary.iloc[1]

    summary_rows = [
        ("Cases in dice_scores.csv (n)", len(all_df), True),
        ("Excluded cases (n)", int(all_df["exclude"].sum()), True),
        ("Cases used (n)", len(df), True),
        ("Settings", f"Dice < {args.dice_cutoff}; HD95 > {args.hd95_cutoff_mm:g} mm; "
                     f"rad {args.rad_rule} + {args.rad_combine}", True),
        ("Missing rating rater 1 / rater 2 (n)", f"{missing_r1} / {missing_r2}", missing_r1 + missing_r2 == 0),
        ("Cases with an empty automatic mask (n)", int(all_df["auto_empty"].eq(1).sum()), True),
        ("Cases with an empty expert mask (n)", int(all_df["expert_empty"].eq(1).sum()),
         int(all_df["expert_empty"].eq(1).sum()) == 0),
        ("Cases where HD95 could not be computed (n)", len(metric_errors), len(metric_errors) == 0),
        ("Dice in dice_scores.csv vs recomputed here: mismatches (n)", dice_vs_csv, dice_vs_csv == 0),
        ("HD95 ours vs table: Pearson r", hd_row["Pearson r"], hd_row["Pearson r"] > 0.95),
        (f"HD95 ours vs table: cases with |diff| > {HD95_TOL_MM:g} mm (n)", int(hd_row["Cases above tolerance (n)"]),
         int(hd_row["Cases above tolerance (n)"]) == 0),
        ("HD95 = 0: table / ours / differ (n)",
         f"{zero_summary.Value[0]} / {zero_summary.Value[1]} / {len(zero_diff)}", len(zero_diff) == 0),
        *[(f"Bad rate, all collections: {name} (%)", bad_rates.iloc[-1][f"{name}: bad (%)"], True)
          for name in rules.values()],
        ("Umbrella check: (rule, alpha, delta) rows with too few bad masks (n)", n_umb_fail, n_umb_fail == 0),
    ]
    summary = pd.DataFrame([{"Item": k, "Value": v, "Status": "OK" if ok else "CHECK"} for k, v, ok in summary_rows])

    # workbook
    files: list[Path] = []
    xlsx = REVIEW_DIR / "labels_review.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
        write_sheet(w, "summary", summary, [(summary["Status"] == "CHECK", None, RED)])
        write_sheet(w, "bad_rates", bad_rates)
        write_sheet(w, "rad_variants", rad_var)
        write_sheet(w, "umbrella_check", umb, [(umb["Enough?"] == "NO", None, RED)])
        write_sheet(w, "rule_agreement", agree, index=True, title="% of cases with the same label (non-missing pairs)")
        r = write_sheet(w, "rater_agreement", rater_cm, index=True, title="Rater 1 (rows) vs rater 2 (columns), counts")
        write_sheet(w, "rater_agreement", kappas, startrow=r, title="Agreement statistics")
        r = write_sheet(w, "hd95_check", metric_summary,
                        [(metric_summary["Cases above tolerance (n)"] > 0, ["Cases above tolerance (n)"], RED)],
                        title="Ours vs quality table (non-excluded cases)")
        write_sheet(w, "hd95_check", readable(mismatches, args), [(np.ones(len(mismatches)), None, RED)], startrow=r,
                    title="Per-case mismatches beyond tolerance (all cases, incl. excluded)")
        r = write_sheet(w, "hd95_zero_check", zero_summary, [(zero_summary.index >= 3, None, RED)]
                        if len(zero_diff) else [], title="HD95 = 0 in the table vs ours")
        write_sheet(w, "hd95_zero_check", readable(zero_diff, args), [(np.ones(len(zero_diff)), None, RED)],
                    startrow=r, title="Cases where only one of the two is 0")
        excl = all_df[all_df["exclude"] == 1][["patient_id", "collection", "exclude_reason", "dice", "dice_table",
                                               "hd95", "hd95_table", "rating_r1", "rating_r2"]]
        write_sheet(w, "excluded", readable(excl, args))
        per_case = readable(all_df, args)
        d_hd = (all_df["hd95"] - all_df["hd95_table"]).abs() > HD95_TOL_MM
        d_dc = (all_df["dice"] - all_df["dice_table"]).abs() > DICE_TOL
        write_sheet(w, "per_case", per_case, [
            (all_df["exclude"] == 1, None, ORANGE),
            (d_hd, ["HD95 ours (mm)", "HD95 table (mm)"], RED),
            (d_dc, ["Dice ours (0-1)", "Dice table (0-1)"], RED),
        ])
        autosize(w)
    files.append(xlsx)

    # figures
    fig_bad_rates(df, rules, "Bad-mask rate per collection by rule", "bad_rate_by_collection.png", files)
    fig_bad_rates(df, variants, "Bad-mask rate per collection, 8 radiologist variants",
                  "rad_variants_by_collection.png", files,
                  colors=list(plt.cm.Blues(np.linspace(0.35, 0.9, 4))) + list(plt.cm.Oranges(np.linspace(0.35, 0.9, 4))))
    fig_dice_vs_hd95(df, args, files)
    fig_metrics_by_rating(df, files)
    k4 = kappas.iloc[0]["Cohen's kappa"]
    fig_heatmap(rater_cm, f"Rater 1 vs rater 2 ratings (n = {int(rater_cm.to_numpy().sum())}, kappa = {k4:.2f})",
                "rater_confusion.png", files, fmt=".0f", cmap="Blues", xlabel="rater 2 rating",
                ylabel="rater 1 rating", cbar_label="cases (n)")
    fig_heatmap(agree, f"Pairwise agreement between label rules (n = {len(df)} cases)", "rule_agreement.png",
                files, fmt=".1f", cmap="viridis", xlabel="rule", ylabel="rule", cbar_label="same label (%)")
    fig_umbrella(umb, rules, int((df["collection"] == "ISPY2").sum()), files)
    fig_metrics_vs_table(df, files)
    fig_disagreements(df, args, files)
    write_readme(args, summary, files)

    print(f"\nLabels: {OUT_DIR / 'labels.csv'} ({len(all_df)} cases, {int(all_df['exclude'].sum())} excluded)")
    print(summary.to_string(index=False))
    print("\nReview files:")
    for f in files:
        print(f"  {f}")


if __name__ == "__main__":
    main()
