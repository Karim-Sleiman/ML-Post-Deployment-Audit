"""Five scoring functions x segmenters x label rules: the audit experiments on each combination.

    python scorers.py labels --segmenter segresnet      # Dice / HD95 labels of the new masks
    python scorers.py reproduce                         # nnU-Net + logistic must equal the existing results
    python scorers.py run --segmenter nnunet|segresnet  # 500 splits for every scorer and rule
    python scorers.py review                            # tables, figures, workbook -> outputs/scorers/review/

Features of new masks: python features.py --masks outputs/segment/<seg>/masks
                       --out outputs/scorers/data/<seg>_features.csv

Segmenters: nnunet (provided masks; existing features.csv and labels.csv), segresnet, swinunetr
(segment.py masks). Scorers (scorer.SCORERS): logistic, xgboost, svm, random_forest, gmm, all on
the same 20 features with the same median imputer and StandardScaler, fixed settings, no tuning;
each outputs S = P(good). Label rules: bad_dice (Dice < 0.9) and bad_hd95 (HD95 > 5 mm) for every
segmenter; bad_rad only for nnunet (the radiologist ratings exist only for the provided masks).

Per split (seeds 0..499, splits.split_ispy2, alpha = 0.1, delta = 0.05) the experiments of
experiments_extra.run_split (shift table, ISPY2 main table with the random baseline, alpha sweep),
plus the ISPY2-test umbrella decisions (subgroups), AUC per group and ties among the class-0
calibration scores. Common case list: ISPY1_1127 and NACT_01 (only two DCE phases, so no new
masks) are dropped for every segmenter; `reproduce` uses the original 1,500 cases.
See docs/experiments/09_scorers.md.
"""

from __future__ import annotations

import os

# Hide the GPU: the pip xgboost build initialises CUDA / NVML on every fit, which takes ~50 s per fit on
# this machine (NVIDIA driver/library mismatch); with no GPU visible a fit takes ~0.1 s. Also keeps this
# script off the GPU while segment.py trains.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from functools import partial  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from config import OUTPUT_DIR  # noqa: E402

SEGMENTERS = ("nnunet", "segresnet", "swinunetr")
MASK_DIRS = {"segresnet": OUTPUT_DIR / "segment" / "segresnet" / "masks",
             "swinunetr": OUTPUT_DIR / "segment" / "swinunetr" / "masks"}
SEG_RULES = {"nnunet": ("bad_dice", "bad_hd95", "bad_rad"), "segresnet": ("bad_dice", "bad_hd95"),
             "swinunetr": ("bad_dice", "bad_hd95")}
ALL_RULES = ("bad_dice", "bad_hd95", "bad_rad")
RULE_LABELS = {"bad_dice": "Dice rule (Dice < 0.9)", "bad_hd95": "HD95 rule (HD95 > 5 mm)",
               "bad_rad": "Radiologist rule (nnU-Net only)"}
DICE_CUTOFF, HD95_CUTOFF_MM = 0.9, 5.0
NO_NEW_MASK = ("ISPY1_1127", "NACT_01")   # only DCE phases 0 and 1; user decision 2026-12-17: drop everywhere
N_SPLITS = 500
SITES = ("ISPY2 test", "DUKE", "ISPY1", "NACT")
SHIFT_SITES = ("DUKE", "ISPY1", "NACT")
AUC_GROUPS = ("ISPY2 train", "ISPY2 test", "DUKE", "ISPY1", "NACT")
OUT_DIR = OUTPUT_DIR / "scorers"
DATA_DIR = OUT_DIR / "data"
RUN_DIR = OUT_DIR / "runs"
REVIEW_DIR = OUT_DIR / "review"
SCORER_COLORS = {"logistic": "#1f77b4", "xgboost": "#ff7f0e", "svm": "#2ca02c", "random_forest": "#d62728",
                 "gmm": "#9467bd"}
DPI = 150
RUN_FILES = ("exp1", "exp2", "exp3", "decisions", "auc", "ties")


# --------------------------------------------------------------------------- labels of new masks
def build_seg_labels(mask_dir: Path, workers: int) -> pd.DataFrame:
    """Dice and HD95 of every mask in mask_dir vs the expert mask (labels.case_metrics), and the
    Dice / HD95 rules exactly as in labels.build_labels (an empty mask with a non-empty expert
    mask is bad under the HD95 rule). bad_rad is missing: there are no ratings for these masks."""
    from labels import EXCLUDE, case_metrics

    pids = sorted(p.name.removesuffix(".nii.gz") for p in mask_dir.glob("*.nii.gz"))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        m = pd.DataFrame(list(ex.map(partial(case_metrics, auto_dir=mask_dir), pids, chunksize=4)))
    m.insert(1, "collection", m.patient_id.str.split("_").str[0])
    m["exclude"] = m.patient_id.isin(EXCLUDE).astype(int)
    m["dice"] = m["dice_recomputed"]
    m["bad_dice"] = (m["dice"] < DICE_CUTOFF).astype(float).where(m["dice"].notna())
    m["bad_hd95"] = (m["hd95"] > HD95_CUTOFF_MM).astype(float).where(m["hd95"].notna())
    m.loc[m["auto_empty"].eq(1) & m["expert_empty"].eq(0), "bad_hd95"] = 1.0
    m["bad_rad"] = np.nan
    return m


def cmd_labels(seg: str, workers: int) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    lab = build_seg_labels(MASK_DIRS[seg], workers)
    out = DATA_DIR / f"{seg}_labels.csv"
    lab.to_csv(out, index=False)
    err = lab[lab.metric_error.fillna("") != ""]
    print(f"{seg}: {len(lab)} cases -> {out} in {time.perf_counter() - t0:.0f} s; metric errors: {len(err)}")
    print(lab[lab.exclude == 0].groupby("collection")[["bad_dice", "bad_hd95"]].agg(["size", "mean"]).round(3))


# --------------------------------------------------------------------------- data
def load(seg: str, common: bool = True) -> pd.DataFrame:
    from scorer import load_data

    if seg == "nnunet":
        df, _ = load_data()
    else:
        df, _ = load_data(DATA_DIR / f"{seg}_features.csv", DATA_DIR / f"{seg}_labels.csv")
        df["bad_rad"] = np.nan
    if common:
        df = df[~df.patient_id.isin(NO_NEW_MASK)].reset_index(drop=True)
    return df


# --------------------------------------------------------------------------- one split
def tie_share(x: np.ndarray) -> float:
    """Share of values equal to at least one other value in x."""
    if len(x) == 0:
        return math.nan
    _, counts = np.unique(x, return_counts=True)
    return float(counts[counts > 1].sum() / len(x))


def run_one(seed: int, df: pd.DataFrame, rule: str, scorer_name: str) -> dict[str, pd.DataFrame]:
    from experiments_extra import ALPHA, DELTA, run_split
    from scorer import auc_good, fit, score
    from splits import split_column, split_ispy2
    from umbrella import umbrella_threshold

    out = {k: pd.DataFrame(v) for k, v in run_split(seed, df, rule=rule, scorer=scorer_name).items()}
    # the same fit again, for the per-patient decisions, AUCs and ties (deterministic: same scores)
    d = df.dropna(subset=[rule]).reset_index(drop=True)
    split = split_column(d, split_ispy2(d, rule, seed)).to_numpy()
    model = fit(d[split == "train"], rule, scorer_name)
    s = score(model, d)
    y = d[rule].astype(int).to_numpy()
    coll = d["collection"].to_numpy()
    cal_bad = s[(split == "calibration") & (y == 1)]
    t = umbrella_threshold(cal_bad, ALPHA, DELTA).t
    t_split = out["exp1"].t.iloc[0]
    if not ((t is None and pd.isna(t_split)) or t == t_split):
        raise RuntimeError(f"refit differs from run_split: seed {seed}, {rule}, {scorer_name}: {t} vs {t_split}")
    tm = split == "test"
    out["decisions"] = pd.DataFrame({"seed": seed, "rule": rule, "patient_id": d.loc[tm, "patient_id"].to_numpy(),
                                     "S": s[tm], "bad": y[tm], "t": t,
                                     "accept": (s[tm] > t).astype(int) if t is not None else -1})
    groups = {"ISPY2 train": split == "train", "ISPY2 calibration": split == "calibration", "ISPY2 test": tm,
              **{site: coll == site for site in SHIFT_SITES}}
    out["auc"] = pd.DataFrame([{"seed": seed, "group": g, "n": int(m.sum()), "n_bad": int(y[m].sum()),
                                "auc": auc_good(y[m], s[m])} for g, m in groups.items()])
    clf = model.named_steps["clf"]
    comps = getattr(clf, "n_components_", [math.nan, math.nan])
    out["ties"] = pd.DataFrame([{"seed": seed, "n_cal_class0": len(cal_bad),
                                 "n_distinct": len(np.unique(cal_bad)), "tied_share": tie_share(cal_bad),
                                 "gmm_components_good": comps[0], "gmm_components_failed": comps[1]}])
    return out


def combo_dir(seg: str, scorer_name: str, rule: str, root: Path = RUN_DIR) -> Path:
    return root / seg / scorer_name / rule


def run_combo(df: pd.DataFrame, seg: str, scorer_name: str, rule: str, jobs: int, root: Path = RUN_DIR) -> None:
    cd = combo_dir(seg, scorer_name, rule, root)
    if all((cd / f"{k}.csv").exists() for k in RUN_FILES):
        print(f"  {seg} / {scorer_name} / {rule}: done, skipping")
        return
    t0 = time.perf_counter()
    res = Parallel(n_jobs=jobs)(delayed(run_one)(s, df, rule, scorer_name) for s in range(N_SPLITS))
    cd.mkdir(parents=True, exist_ok=True)
    for k in RUN_FILES:
        pd.concat([r[k] for r in res], ignore_index=True).to_csv(cd / f"{k}.csv", index=False)
    print(f"  {seg} / {scorer_name} / {rule}: {N_SPLITS} splits in {time.perf_counter() - t0:.0f} s", flush=True)


def cmd_run(seg: str, scorers: list[str], jobs: int) -> None:
    df = load(seg)
    print(f"{seg}: {len(df)} cases {df.collection.value_counts().to_dict()}")
    other = [s for s in SEGMENTERS if s != seg and (s == "nnunet" or (DATA_DIR / f"{s}_labels.csv").exists())]
    for o in other:   # the same case list for every segmenter
        ids = set(load(o).patient_id)
        if ids != set(df.patient_id):
            raise SystemExit(f"case lists differ between {seg} and {o}: {sorted(ids ^ set(df.patient_id))[:10]}")
    for scorer_name in scorers:
        for rule in SEG_RULES[seg]:
            run_combo(df, seg, scorer_name, rule, jobs)


# --------------------------------------------------------------------------- reproduction check
def cmd_reproduce(jobs: int) -> None:
    """nnU-Net + logistic on the original 1,500 cases must equal experiments_extra, run_audit and scorer."""
    from scorer import fit, score
    from splits import split_column, split_ispy2

    root = OUT_DIR / "reproduce_1500"
    df = load("nnunet", common=False)
    print(f"Reproduction: nnunet, logistic, {len(df)} cases")
    for rule in ALL_RULES:
        run_combo(df, "nnunet", "logistic", rule, jobs, root=root)
    rows = []

    def add(check, diff, n, tol=0.0):
        rows.append({"Check": check, "Rows compared": n, "Max abs difference": diff, "Pass": bool(diff <= tol)})

    ee = OUTPUT_DIR / "experiments_extra"
    for k in ("exp1", "exp2", "exp3"):
        old = pd.read_csv(ee / f"{k}_per_split.csv")
        new = pd.read_csv(combo_dir("nnunet", "logistic", "bad_dice", root) / f"{k}.csv")
        num = [c for c in old.columns if pd.api.types.is_numeric_dtype(old[c]) and c in new.columns]
        same_shape = old.shape == new.shape and list(old.columns) == list(new.columns)
        diff = float(np.nanmax(np.abs(old[num].astype(float).to_numpy() - new[num].astype(float).to_numpy()))) \
            if same_shape else math.inf
        nan_same = same_shape and bool((old[num].isna().to_numpy() == new[num].isna().to_numpy()).all())
        add(f"experiments_extra {k}_per_split.csv (Dice rule)", diff if nan_same else math.inf, len(old))
    dec_old = pd.read_csv(OUTPUT_DIR / "audit" / "test_decisions.csv")
    dec_new = pd.concat([pd.read_csv(combo_dir("nnunet", "logistic", r, root) / "decisions.csv") for r in ALL_RULES])
    m = dec_old.merge(dec_new, on=["seed", "rule", "patient_id"], suffixes=("_old", "_new"), how="outer",
                      indicator=True)
    both = m["_merge"] == "both"
    diff = max(float((m.S_old - m.S_new).abs().max()), float((m.t_old - m.t_new).abs().max()),
               float((m.accept_old != m.accept_new).sum())) if both.all() else math.inf
    add("run_audit test_decisions.csv (all three rules: S, t, accept)", diff, len(m))
    ps = pd.read_csv(OUTPUT_DIR / "audit" / "per_seed.csv")
    ref = ps[(ps.alpha == 0.1) & (ps.delta == 0.05)]
    for rule in ALL_RULES:
        e1 = pd.read_csv(combo_dir("nnunet", "logistic", rule, root) / "exp1.csv")
        e2 = pd.read_csv(combo_dir("nnunet", "logistic", rule, root) / "exp2.csv")
        a = ref[(ref.rule == rule) & (ref.method == "umbrella") & ref.site.isin(SHIFT_SITES)].merge(
            e1, on=["seed", "site"], suffixes=("_old", "_new"))
        add(f"run_audit per_seed.csv umbrella Type I and Delta on shift sites ({rule})",
            float(max((a.type1_old - a.type1_new).abs().max(), (a.delta_ks - a.delta_new).abs().max())), len(a))
        b = ref[(ref.rule == rule) & (ref.site == "ISPY2 test")].merge(e2, on=["seed", "method"],
                                                                       suffixes=("_old", "_new"))
        add(f"run_audit per_seed.csv ISPY2-test Type I / II, 3 thresholds ({rule})",
            float(max((b.type1_old - b.type1_new).abs().max(), (b.type2_old - b.type2_new).abs().max())), len(b))
    sc = pd.read_csv(OUTPUT_DIR / "scorer" / "scores.csv")
    for rule in ALL_RULES:
        d = df.dropna(subset=[rule]).reset_index(drop=True)
        split = split_column(d, split_ispy2(d, rule, 0)).to_numpy()
        s = pd.Series(score(fit(d[split == "train"], rule), d), index=d.patient_id)
        old = sc.set_index("patient_id")[f"S_{rule}"].dropna()
        add(f"scorer.py scores.csv seed 0 ({rule})", float((old - s.reindex(old.index)).abs().max()), len(old))
    from experiments_extra import table1, table2, table3
    for name, fn, k in (("table1_shift", table1, "exp1"), ("table2_random_baseline", table2, "exp2"),
                        ("table3_alpha_sweep", table3, "exp3")):
        old = pd.read_csv(ee / f"{name}.csv")
        new = fn(pd.read_csv(combo_dir("nnunet", "logistic", "bad_dice", root) / f"{k}.csv"))
        num = old.select_dtypes("number").columns
        add(f"experiments_extra {name}.csv", float(np.nanmax(np.abs(old[num].to_numpy() - new[num].to_numpy()))),
            len(old), tol=1e-12)
    rep = pd.DataFrame(rows)
    rep.to_csv(OUT_DIR / "reproduction_check.csv", index=False)
    print(rep.to_string(index=False))
    if not rep.Pass.all():
        raise SystemExit("REPRODUCTION FAILED: see outputs/scorers/reproduction_check.csv")
    print("Reproduction: all checks pass.")


# --------------------------------------------------------------------------- review
def available_combos() -> list[tuple[str, str, str]]:
    from scorer import SCORERS
    return [(g, s, r) for g in SEGMENTERS for s in SCORERS for r in SEG_RULES[g]
            if all((combo_dir(g, s, r) / f"{k}.csv").exists() for k in RUN_FILES)]


def read_combo(seg, scorer_name, rule) -> dict[str, pd.DataFrame]:
    return {k: pd.read_csv(combo_dir(seg, scorer_name, rule) / f"{k}.csv") for k in RUN_FILES}


def tag(df: pd.DataFrame, seg, scorer_name, rule) -> pd.DataFrame:
    df = df.copy()
    df.insert(0, "Rule", rule)
    df.insert(0, "Scorer", scorer_name)
    df.insert(0, "Segmenter", seg)
    return df


def q(x, p) -> float:
    x = pd.Series(x, dtype=float).dropna()
    return float(np.percentile(x, p)) if len(x) else math.nan


def fig_type1_by_site(runs, seg, rule, scorers, files) -> None:
    from experiments_extra import ALPHA, DELTA
    fig, ax = plt.subplots(figsize=(11, 5))
    w = 0.8 / len(scorers)
    nbad, ax_data = {}, []
    for i, sc in enumerate(scorers):
        r = runs[(seg, sc, rule)]
        e1, e2 = r["exp1"], r["exp2"]
        um = e2[(e2.method == "umbrella") & e2.certified]
        data = [um.type1.to_numpy()] + [e1[(e1.site == s) & e1.t.notna()].type1.to_numpy() for s in SHIFT_SITES]
        if i == 0:
            nbad = {"ISPY2 test": um.n_test_class0.mean()}
            dec = r["decisions"]
        ax_data += [x for x in data if len(x)]
        pos = np.arange(len(SITES)) - 0.4 + w * (i + 0.5)
        bp = ax.boxplot(data, positions=pos, widths=w * 0.85, patch_artist=True, flierprops={"markersize": 1.5})
        for b in bp["boxes"]:
            b.set_facecolor(SCORER_COLORS[sc])
            b.set_alpha(0.6)
        ax.plot([], [], "s", color=SCORER_COLORS[sc], label=f"{sc} (certified {len(um)}/{N_SPLITS})")
    lab = runs[(seg, scorers[0], rule)]["auc"]
    for s in SHIFT_SITES:
        nbad[s] = lab[lab.group == s].n_bad.iloc[0]
    ax.axhline(ALPHA, color="k", ls="--", lw=1.2, label=f"α = {ALPHA}")
    ax.set_xticks(np.arange(len(SITES)), [f"{s}\n(failed n≈{nbad[s]:.0f})" for s in SITES])
    top = max(float(np.nanmax(np.concatenate([np.atleast_1d(x) for x in ax_data]))) if ax_data else 1.0, 0.3)
    ax.set(ylabel="Umbrella Type I (share of failed masks accepted)", ylim=(-0.02, min(1.02, top + 0.08)),
           title=f"Umbrella Type I by site, {seg} masks, {RULE_LABELS[rule]}: {N_SPLITS} splits "
                 f"(α = {ALPHA}, δ = {DELTA}; threshold from ISPY2 calibration)")
    ax.title.set_fontsize(10)
    ax.legend(fontsize=8, loc="upper left")
    path = REVIEW_DIR / f"type1_by_site_{seg}_{rule}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    files.append(path)


def fig_type2(runs, combos, files) -> None:
    from experiments_extra import ALPHA, DELTA
    from scorer import SCORERS
    rules = [r for r in ALL_RULES if any(c[2] == r for c in combos)]
    fig, axes = plt.subplots(1, len(rules), figsize=(5.5 * len(rules), 4.8), sharey=True, squeeze=False)
    for ax, rule in zip(axes[0], rules):
        segs = [g for g in SEGMENTERS if any(c[0] == g and c[2] == rule for c in combos)]
        w = 0.8 / len(SCORERS)
        for i, sc in enumerate(SCORERS):
            mean, lo, hi, xs = [], [], [], []
            for j, g in enumerate(segs):
                if (g, sc, rule) not in runs:
                    continue
                e2 = runs[(g, sc, rule)]["exp2"]
                t2 = e2[(e2.method == "umbrella") & e2.certified].type2
                mean.append(t2.mean()), lo.append(q(t2, 5)), hi.append(q(t2, 95)), xs.append(j - 0.4 + w * (i + 0.5))
            m = np.array(mean)
            ax.bar(xs, m, w * 0.9, color=SCORER_COLORS[sc], alpha=0.8, label=sc if rule == rules[0] else None)
            ax.errorbar(xs, m, yerr=[m - np.array(lo), np.array(hi) - m], fmt="none", ecolor="k", capsize=2, lw=0.8)
        ax.set_xticks(range(len(segs)), segs)
        ax.set(title=RULE_LABELS[rule], ylim=(0, 1), xlabel="segmenter")
        ax.title.set_fontsize(10)
    axes[0][0].set_ylabel("Umbrella Type II on ISPY2 test (share of good masks rejected)")
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=len(SCORERS), fontsize=9,
               title="scoring function", title_fontsize=9)
    fig.suptitle(f"Umbrella Type II by scoring function: mean over certified splits of {N_SPLITS}, "
                 f"bars = 5–95% over splits (α = {ALPHA}, δ = {DELTA})", fontsize=10)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    path = REVIEW_DIR / "type2_by_scorer.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    files.append(path)


def forest_multi(aggs: dict[str, pd.DataFrame], value, lo, hi, xlabel, title, path, files, vlines, xlim=(0, 1),
                 count=("Mean bad per seed", "failed")):
    from subgroups import level_order
    order = level_order(next(iter(aggs.values())))
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(order) + 2))
    ys = np.arange(len(order))[::-1].astype(float)
    k = len(aggs)
    for i, (sc, a) in enumerate(aggs.items()):
        idx = a.set_index(["Variable", "Level"])
        off = (i - (k - 1) / 2) * 0.14
        for y, key in zip(ys, order):
            if key not in idx.index:
                continue
            r = idx.loc[key]
            v, lo_, hi_ = r[value], r[lo], r[hi]
            if not np.isnan(v):
                ax.errorbar(v, y + off, xerr=[[max(v - lo_, 0)], [max(hi_ - v, 0)]], fmt="o", ms=3, capsize=2,
                            color=SCORER_COLORS[sc], lw=0.8)
        ax.plot([], [], "o", color=SCORER_COLORS[sc], label=sc)
    for x, style, label in vlines:
        ax.axvline(x, color="k", ls=style, lw=1, label=label)
    first = next(iter(aggs.values())).set_index(["Variable", "Level"])
    ax.set_yticks(ys, [f"{v}: {lv} ({count[1]}/split≈{first.loc[(v, lv), count[0]]:.1f})"
                       if (v, lv) in first.index else f"{v}: {lv}" for v, lv in order], fontsize=7)
    ax.set(xlabel=xlabel, xlim=xlim, title=title)
    ax.title.set_fontsize(9)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.045), ncol=len(aggs) + len(vlines))
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    files.append(path)


def subgroup_analysis(runs, combos, lab_all, files):
    from subgroups import aggregate, bad_rate_table, forest, load_groups, per_seed_group_metrics
    from umbrella import REF_ALPHA
    groups, _, _ = load_groups()
    aggs, brs = [], []
    for seg in SEGMENTERS:
        for rule in SEG_RULES[seg]:
            scs = [c[1] for c in combos if c[0] == seg and c[2] == rule]
            if not scs:
                continue
            per = {}
            for sc in scs:
                dec = runs[(seg, sc, rule)]["decisions"]
                pg = per_seed_group_metrics(dec, groups)
                a = aggregate(pg, dec, groups, dec.seed.nunique())
                per[sc] = a
                aggs.append(tag(a.drop(columns=["Rule"]), seg, sc, rule))
            n = N_SPLITS
            lbl = f"{seg} masks, {RULE_LABELS[rule]}"
            for value, lo, hi, xlabel, name, vl, xlim, count in (
                    ("Mean Type 1", "P5 Type 1", "P95 Type 1", "Type I (share of failed masks accepted)", "type1",
                     [(REF_ALPHA, "--", f"α = {REF_ALPHA}")], (0, 0.6), ("Mean bad per seed", "failed")),
                    ("Mean Type 2", "P5 Type 2", "P95 Type 2", "Type II (share of good masks rejected)", "type2", [],
                     (0, 1), ("Mean good per seed", "good")),
                    ("Mean AUC", "P5 AUC", "P95 AUC", "AUC of S (good vs failed)", "auc", [(0.5, ":", "chance")],
                     (0, 1), ("Mean bad per seed", "failed"))):
                forest_multi(per, value, lo, hi, xlabel,
                             f"Subgroups of ISPY2 test, {lbl}:\n{value.replace('Type 1', 'Type I').replace('Type 2', 'Type II')}"
                             f" per scoring function, mean over {n} splits, bar = P5–P95 (umbrella, α = {REF_ALPHA})",
                             REVIEW_DIR / f"forest_{name}_{seg}_{rule}.png", files, vl, xlim, count)
            lab = lab_all[(lab_all.Segmenter == seg) & (lab_all.collection == "ISPY2")]
            lab = lab[["patient_id", *ALL_RULES]].merge(groups, on="patient_id", how="left")
            br = bad_rate_table(lab)
            br = br[br.Rule == rule]
            brs.append(tag(br.drop(columns=["Rule"]), seg, "all", rule))
            forest(br, "Bad rate", "CI low", "CI high", "failed-mask rate (95% Wilson CI)",
                   f"Failed-mask rate by group, ISPY2, {lbl} (right: n patients)",
                   REVIEW_DIR / f"forest_failed_rate_{seg}_{rule}.png", files,
                   [(float(br["Overall bad rate (ISPY2)"].iloc[0]), ":", "overall ISPY2 rate")], "Patients (n)", "{:.0f}")
    return pd.concat(aggs, ignore_index=True), pd.concat(brs, ignore_index=True)


def cmd_review() -> None:
    from experiments_extra import ALPHA, DELTA, table1, table2, table3
    from labels import ORANGE, RED, autosize, write_sheet
    from scorer import SCORERS

    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    combos = available_combos()
    print(f"Combinations with results: {len(combos)}")
    runs = {c: read_combo(*c) for c in combos}
    segs = [g for g in SEGMENTERS if any(c[0] == g for c in combos)]

    comp, auc0, t1s, t2s, t3s, ties = [], [], [], [], [], []
    for c in combos:
        r = runs[c]
        t1, t2, t3 = table1(r["exp1"]), table2(r["exp2"]), table3(r["exp3"])
        t1s.append(tag(t1, *c)), t2s.append(tag(t2, *c)), t3s.append(tag(t3, *c))
        a = r["auc"]
        a0 = a[(a.seed == 0) & a.group.isin(AUC_GROUPS)].set_index("group")
        auc0.append({"Segmenter": c[0], "Scorer": c[1], "Rule": c[2],
                     **{f"AUC {g}": a0.loc[g, "auc"] for g in AUC_GROUPS},
                     **{f"n {g} (failed)": f"{a0.loc[g, 'n']} ({a0.loc[g, 'n_bad']})" for g in AUC_GROUPS}})
        u = t2.set_index("Threshold").loc["Umbrella"]
        e2 = r["exp2"]
        um = e2[e2.method == "umbrella"]
        test_auc = a[a.group == "ISPY2 test"].auc
        row = {"Segmenter": c[0], "Scorer": c[1], "Rule": c[2],
               "Test AUC (mean over splits)": test_auc.mean(),
               "Certified splits (share)": um.certified.mean(),
               "Umbrella violation": u["Violation"], "Noise only": u["Noise only"], "Mean Type I": u["Type I"],
               "Mean Type II": u["Type II"], "Failed among accepted": u["Failed among acc."]}
        for _, s1 in t1.iterrows():
            row[f"Violation {s1.Site}"] = s1["Violation (original t)"]
        comp.append(row)
        ti = r["ties"]
        ties.append({"Segmenter": c[0], "Scorer": c[1], "Rule": c[2],
                     "Mean class-0 calibration scores (n)": ti.n_cal_class0.mean(),
                     "Mean distinct values (n)": ti.n_distinct.mean(),
                     "Tied share, mean over splits": ti.tied_share.mean(),
                     "Tied share, max over splits": ti.tied_share.max(),
                     "Splits with any tie (share)": (ti.tied_share > 0).mean(),
                     "GMM components good: values (share of splits)":
                         ", ".join(f"{int(k)}: {v:.2f}" for k, v in ti.gmm_components_good.value_counts(normalize=True)
                                   .sort_index().items()) if c[1] == "gmm" else "",
                     "GMM components failed: values (share of splits)":
                         ", ".join(f"{int(k)}: {v:.2f}" for k, v in ti.gmm_components_failed.value_counts(normalize=True)
                                   .sort_index().items()) if c[1] == "gmm" else ""})
    comp, auc0, ties = pd.DataFrame(comp), pd.DataFrame(auc0), pd.DataFrame(ties)
    t1s, t2s, t3s = (pd.concat(x, ignore_index=True) for x in (t1s, t2s, t3s))

    # labels of every segmenter on the common case list
    lab_all = []
    for g in segs:
        lab = (pd.read_csv(OUTPUT_DIR / "labels" / "labels.csv") if g == "nnunet"
               else pd.read_csv(DATA_DIR / f"{g}_labels.csv"))
        lab = lab[(lab.exclude == 0) & ~lab.patient_id.isin(NO_NEW_MASK)]
        ids = set(load(g).patient_id)
        lab = lab[lab.patient_id.isin(ids)]
        lab_all.append(lab[["patient_id", "collection", "dice", "hd95", *ALL_RULES]].assign(Segmenter=g))
    lab_all = pd.concat(lab_all, ignore_index=True)
    lab_site = []
    for (g, site), x in lab_all.groupby(["Segmenter", "collection"], sort=False):
        for rule in SEG_RULES[g]:
            y = x[rule].dropna()
            lab_site.append({"Segmenter": g, "Site": site, "Rule": rule, "Cases (n)": len(y), "Failed (n)": int(y.sum()),
                             "Failed rate": y.mean(), "Mean Dice": x.dice.mean(), "Median HD95 (mm)": x.hd95.median()})
    lab_site = pd.DataFrame(lab_site)

    files: list[Path] = []
    for g in segs:
        for rule in SEG_RULES[g]:
            scs = [c[1] for c in combos if c[0] == g and c[2] == rule]
            if scs:
                fig_type1_by_site(runs, g, rule, scs, files)
    fig_type2(runs, combos, files)
    sub_agg, sub_br = subgroup_analysis(runs, combos, lab_all, files)

    # markdown comparison tables
    md_cols = ["Segmenter", "Scorer", "Test AUC (mean over splits)", "Umbrella violation", "Noise only", "Mean Type I",
               "Mean Type II", "Failed among accepted", "Violation DUKE", "Violation ISPY1", "Violation NACT"]
    md = []
    for rule in ALL_RULES:
        x = comp[comp.Rule == rule]
        if x.empty:
            continue
        x[["Rule", *md_cols]].to_csv(OUT_DIR / f"comparison_{rule}.csv", index=False)
        lines = ["| " + " | ".join(md_cols) + " |", "|" + "---|" * len(md_cols)]
        for _, r in x.iterrows():
            lines.append("| " + " | ".join(str(r[cn]) if isinstance(r[cn], str) else f"{r[cn]:.3f}"
                                           for cn in md_cols) + " |")
        md.append(f"### {RULE_LABELS[rule]} (α = {ALPHA}, δ = {DELTA}, {N_SPLITS} splits)\n\n" + "\n".join(lines))
    (OUT_DIR / "comparison.md").write_text("\n\n".join(md) + "\n")
    files.append(OUT_DIR / "comparison.md")

    settings = pd.DataFrame([
        {"Item": "Features", "Setting": "20 features of features.py; median imputer + StandardScaler fitted on ISPY2 train"},
        {"Item": "logistic", "Setting": "LogisticRegression(max_iter=1000) (unchanged)"},
        {"Item": "xgboost", "Setting": "XGBClassifier(random_state=0, n_jobs=1), otherwise defaults (xgboost 3.2.0)"},
        {"Item": "svm", "Setting": "SVC(kernel='rbf', probability=True, random_state=0), default C and gamma"},
        {"Item": "random_forest", "Setting": "RandomForestClassifier(n_estimators=500, random_state=0, n_jobs=1)"},
        {"Item": "gmm", "Setting": "per class GaussianMixture(k, covariance_type='full', random_state=0), "
                                   "k = 1..5 by BIC on that class's training rows; Bayes rule with training class shares"},
        {"Item": "Score", "Setting": "S = P(good) = 1 - P(failed); accept if S > t; no tuning in any split"},
        {"Item": "Splits", "Setting": f"splits.split_ispy2 60/20/20, seeds 0..{N_SPLITS - 1}; alpha = {ALPHA}, delta = {DELTA}"},
        {"Item": "Label rules", "Setting": f"Dice < {DICE_CUTOFF}; HD95 > {HD95_CUTOFF_MM:g} mm; radiologist (nnunet only)"},
        {"Item": "Cases", "Setting": f"common list for every segmenter; dropped {', '.join(NO_NEW_MASK)} (two DCE phases, "
                                     f"no new mask) and exclude == 1 (DUKE_681, DUKE_847)"},
        {"Item": "Segmenters run", "Setting": ", ".join(segs)},
    ])
    rep = pd.read_csv(OUT_DIR / "reproduction_check.csv")
    xlsx = REVIEW_DIR / "scorers_review.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
        flags = [(comp["Mean Type I"] > ALPHA, ["Mean Type I"], RED),
                 (comp["Umbrella violation"] > comp["Noise only"] + 0.05, ["Umbrella violation"], RED),
                 (comp["Certified splits (share)"] < 1, ["Certified splits (share)"], ORANGE),
                 *[(comp[f"Violation {s}"] > 0.5, [f"Violation {s}"], RED) for s in SHIFT_SITES]]
        write_sheet(w, "summary", comp.round(4), flags,
                    title=f"Comparison, alpha = {ALPHA}, delta = {DELTA}, {N_SPLITS} splits. Red: mean Type I > alpha, "
                          f"violation > noise only + 0.05, or site violation > 0.5; orange: not certified in every split")
        for rule in ALL_RULES:
            x = comp[comp.Rule == rule].reset_index(drop=True)
            if len(x):
                write_sheet(w, f"comparison_{rule}", x.round(4),
                            [(x["Mean Type I"] > ALPHA, ["Mean Type I"], RED),
                             (x["Umbrella violation"] > x["Noise only"] + 0.05, ["Umbrella violation"], RED)],
                            title=RULE_LABELS[rule])
        write_sheet(w, "auc_seed0", auc0.round(4), [(auc0[f"AUC {g}"] < 0.6, [f"AUC {g}"], ORANGE) for g in AUC_GROUPS],
                    title="AUC of S (good vs failed), split seed 0; orange = AUC < 0.6")
        write_sheet(w, "ispy2_main", t2s.round(4), [((t2s.Threshold != "Fixed") & (t2s["Type I"] > ALPHA), ["Type I"], RED)],
                    title="ISPY2 test: umbrella, naive, fixed (t = 0.5) and random-score baseline; red = mean Type I > alpha")
        write_sheet(w, "alpha_sweep", t3s.round(4), [(t3s["Certifiable (share)"] < 1, ["Certifiable (share)"], ORANGE)],
                    title="Umbrella on ISPY2 test for alpha = 0.01, 0.05, 0.1, 0.2; orange = not always certifiable")
        write_sheet(w, "shift", t1s.round(4), [(t1s["Violation (original t)"] > 0.5, ["Violation (original t)"], RED)],
                    title="Shift sites with the ISPY2-calibrated umbrella threshold (Delta = KS on class-0 scores)")
        write_sheet(w, "ties", ties.round(4), [(ties["Tied share, mean over splits"] > 0, ["Tied share, mean over splits"], ORANGE)],
                    title="Ties among the class-0 (failed) calibration scores; the umbrella assumes continuous scores")
        write_sheet(w, "labels_by_site", lab_site.round(4), title="Failed-mask rate per segmenter, site and rule")
        flag = (sub_agg["Mean Type 1"] > ALPHA) | (sub_agg["Share of seeds with Type 1 > alpha"] > 0.2)
        write_sheet(w, "subgroups", sub_agg.round(4), [(flag, None, RED)],
                    title="ISPY2-test subgroups (subgroups.aggregate); red = mean Type I > alpha or share of splits > 0.2")
        write_sheet(w, "subgroup_failed_rate", sub_br.round(4), title="Failed-mask rate by subgroup, all ISPY2 patients")
        write_sheet(w, "reproduction", rep, [(~rep.Pass, None, RED)],
                    title="nnU-Net + logistic on the original 1,500 cases vs the existing results (must be identical)")
        write_sheet(w, "settings", settings)
        write_sheet(w, "per_case", lab_all.round(4).rename(columns={"dice": "Dice (0-1)", "hd95": "HD95 (mm)"}),
                    title="Per case and segmenter: Dice, HD95 and labels (1 = failed)")
        autosize(w)
    files.insert(0, xlsx)
    write_readme(segs, files)
    files.append(REVIEW_DIR / "README.md")
    print("\n" + "\n\n".join(md))
    print("\nTies:\n" + ties.round(3).to_string(index=False))
    print("\nReview files:")
    for f in files:
        print(f"  {f}")


def write_readme(segs, files) -> None:
    names = sorted(p.name for p in files if p.suffix == ".png")
    (REVIEW_DIR / "README.md").write_text(f"""# Scoring functions x segmenters — scorers.py

Segmenters run: {", ".join(segs)}. Scorers: logistic, xgboost, svm, random_forest, gmm (settings in the
workbook sheet `settings`; no tuning). Every combination of segmenter, scorer and label rule is run on the same
{N_SPLITS} ISPY2 splits (seeds 0..{N_SPLITS - 1}) with alpha = 0.1 and delta = 0.05, using
experiments_extra.run_split and the existing table functions. Per-split results:
outputs/scorers/runs/<segmenter>/<scorer>/<rule>/. Commands and decisions: docs/experiments/09_scorers.md.

| File | How it was made | What to check |
|---|---|---|
| scorers_review.xlsx / summary | One row per segmenter x scorer x rule: test AUC (mean over splits), umbrella violation vs noise only, Type I, Type II, failed among accepted, violation per shift site | Umbrella violation close to noise only and mean Type I <= alpha for every row (red if not) |
| scorers_review.xlsx / comparison_<rule> | Same, one sheet per label rule | |
| scorers_review.xlsx / auc_seed0 | AUC per group for split seed 0 | Train vs test gap (overfitting, e.g. random forest / xgboost); shift-site drop |
| scorers_review.xlsx / ispy2_main | experiments_extra.table2 per combination | Random baseline keeps Type I; fixed t = 0.5 does not |
| scorers_review.xlsx / alpha_sweep | experiments_extra.table3 per combination | alpha = 0.01 not certifiable when class-0 calibration n < 299 |
| scorers_review.xlsx / shift | experiments_extra.table1 per combination | Delta and violations per site |
| scorers_review.xlsx / ties | Share of tied class-0 calibration scores; GMM components chosen | Ties (reported only, nothing changed) |
| scorers_review.xlsx / labels_by_site | Failed-mask rate per segmenter, site and rule | Rates differ between segmenters |
| scorers_review.xlsx / subgroups, subgroup_failed_rate | subgroups.aggregate / bad_rate_table per combination | Red rows |
| scorers_review.xlsx / reproduction | nnU-Net + logistic (1,500 cases) vs existing per-split results and tables | All pass, difference 0 |
| scorers_review.xlsx / per_case | Dice, HD95, labels per case and segmenter | Spot checks |
| type2_by_scorer.png | Mean umbrella Type II on ISPY2 test per scorer, grouped by segmenter, 5–95% over splits | Which scorer rejects fewest good masks |
| type1_by_site_<seg>_<rule>.png | Umbrella Type I per split on ISPY2 test and each shift site, per scorer | ISPY2 test under alpha; shift sites |
| forest_type1/type2/auc_<seg>_<rule>.png | Subgroup Type I / Type II / AUC per scorer (mean, P5–P95 over splits) | Subgroups far above alpha |
| forest_failed_rate_<seg>_<rule>.png | Failed-mask rate per subgroup (Wilson CI); same for every scorer | |
| ../comparison.md, ../comparison_<rule>.csv | The comparison tables in markdown / csv | |

Figures: {", ".join(names)}
""")


def main() -> None:
    from scorer import SCORERS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("labels")
    p.add_argument("--segmenter", choices=list(MASK_DIRS), required=True)
    p.add_argument("--workers", type=int, default=12)
    p = sub.add_parser("reproduce")
    p.add_argument("--jobs", type=int, default=12)
    p = sub.add_parser("run")
    p.add_argument("--segmenter", choices=SEGMENTERS, required=True)
    p.add_argument("--scorers", nargs="+", choices=SCORERS, default=list(SCORERS))
    p.add_argument("--jobs", type=int, default=12)
    sub.add_parser("review")
    a = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if a.cmd == "labels":
        cmd_labels(a.segmenter, a.workers)
    elif a.cmd == "reproduce":
        cmd_reproduce(a.jobs)
    elif a.cmd == "run":
        cmd_run(a.segmenter, a.scorers, a.jobs)
    elif a.cmd == "review":
        cmd_review()
    (OUT_DIR / f"run_info_{a.cmd}.json").write_text(json.dumps({"args": vars(a), "time": time.ctime()}, indent=2))


if __name__ == "__main__":
    main()
