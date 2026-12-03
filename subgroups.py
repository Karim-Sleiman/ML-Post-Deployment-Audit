"""Subgroup audit inside ISPY2: does the umbrella threshold protect all patient groups equally?

    python subgroups.py

Inputs: outputs/labels/labels.csv (bad-mask labels), the clinical xlsx (metadata), and
outputs/audit/test_decisions.csv (run_audit.py: per seed and rule, the ISPY2-test patients,
their score S, label, umbrella t at alpha = 0.1 / delta = 0.05 and accept decision).
Metadata is used for analysis only, never as scorer features.

1. Segmentation-model bias: bad-mask rate per group level on all ISPY2 cases (Wilson CI).
2. Audit bias: per seed, per group level of that seed's ISPY2-test patients: Type 1, Type 2,
   bad among accepted, AUC (if both classes), counts; aggregated over the 500 seeds.
3. Certifiability: expected bad masks of the level in a 20% calibration split vs n_min.

Writes outputs/subgroups/{group_map.csv, per_seed_groups.csv} and outputs/subgroups/review/.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from config import DATABASE, OUTPUT_DIR  # noqa: E402
from umbrella import REF_ALPHA, REF_DELTA, n_min, wilson  # noqa: E402

ROOT = Path(DATABASE).expanduser()
XLSX = ROOT / "clinical_and_imaging_info.xlsx"
LABELS_CSV = OUTPUT_DIR / "labels" / "labels.csv"
DECISIONS_CSV = OUTPUT_DIR / "audit" / "test_decisions.csv"
OUT_DIR = OUTPUT_DIR / "subgroups"
REVIEW_DIR = OUT_DIR / "review"
SITE = "ISPY2"
RULES = ("bad_dice", "bad_rad", "bad_hd95")
RULE_LABELS = {"bad_dice": "Dice (main)", "bad_rad": "Radiologist (clinical)", "bad_hd95": "HD95 (sensitivity)"}
CALIB_FRACTION = 0.2
NMIN_SETTINGS = ((0.1, 0.05), (0.05, 0.05))
SHARE_FLAG = 0.2
DPI = 150

ETHNICITY_OTHER = {"multiple race", "hawaiian/pacific islander", "american indian/alaskan native"}
VARIABLES = {  # name: (source column, description of the mapping)
    "age_group": ("age", "<40, 40-49, 50-59, 60-69, >=70 years"),
    "menopause": ("menopause", "pre (both spellings of 'pre (<6 months since LMP ...)'), peri, post"),
    "breast_density": ("breast_density", "BI-RADS A-D"),
    "ethnicity": ("ethnicity", "caucasian, african american, asian; 'other' = multiple race (7), "
                               "hawaiian/pacific islander (5), american indian/alaskan native (4)"),
    "tumor_subtype": ("tumor_subtype", "as in the xlsx"),
    "manufacturer": ("manufacturer", "as in the xlsx"),
    "field_strength": ("field_strength", "1.5 T, 3.0 T"),
}
UNKNOWN = "unknown"


# --------------------------------------------------------------------------- metadata
def age_group(a) -> str:
    if pd.isna(a):
        return UNKNOWN
    a = float(a)
    return "<40" if a < 40 else "40-49" if a < 50 else "50-59" if a < 60 else "60-69" if a < 70 else ">=70"


def menopause_level(v) -> str:
    if pd.isna(v):
        return UNKNOWN
    v = str(v).strip().lower()
    for lvl in ("pre", "peri", "post"):
        if v.startswith(lvl):
            return lvl
    return UNKNOWN


def density_level(v) -> str:
    if pd.isna(v) or str(v).strip() == "":
        return UNKNOWN
    v = str(v).strip().upper()
    v = v[-1] if v and v[-1] in "ABCD" else v
    return v if v in {"A", "B", "C", "D"} else UNKNOWN


def ethnicity_level(v) -> str:
    if pd.isna(v):
        return UNKNOWN
    v = str(v).strip().lower()
    return "other" if v in ETHNICITY_OTHER else v


def field_level(v) -> str:
    return UNKNOWN if pd.isna(v) else f"{float(v):.1f} T"


def plain(v) -> str:
    return UNKNOWN if pd.isna(v) or str(v).strip() == "" else str(v).strip()


MAPPERS = {"age_group": age_group, "menopause": menopause_level, "breast_density": density_level,
           "ethnicity": ethnicity_level, "tumor_subtype": plain, "manufacturer": plain, "field_strength": field_level}


def load_groups() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Group levels for every ISPY2 patient, the mapping summary, and the available columns."""
    x = pd.read_excel(XLSX, sheet_name="dataset_info")
    x = x[x["dataset"] == SITE].reset_index(drop=True)
    groups = pd.DataFrame({"patient_id": x["patient_id"]})
    mapping_rows = []
    for var, (col, desc) in VARIABLES.items():
        groups[var] = x[col].map(MAPPERS[var])
        raw_missing = int(x[col].isna().sum() + (x[col].astype(str).str.strip() == "").sum())
        counts = groups[var].value_counts()
        mapping_rows.append({"Variable": var, "Source column (xlsx)": col, "Mapping": desc,
                             "Levels (n patients)": ", ".join(f"{k} ({v})" for k, v in counts.items()),
                             "Raw missing (n)": raw_missing, "Mapped to 'unknown' (n)": int(counts.get(UNKNOWN, 0)),
                             "Patients (n)": len(groups)})
    # available metadata columns: xlsx and the per-patient JSON files read by data.py
    from data import read_patient_info
    avail = [{"Source": "clinical_and_imaging_info.xlsx", "Column": c, "Non-missing in ISPY2 (n)": int(x[c].notna().sum()),
              "Distinct values": int(x[c].nunique())} for c in x.columns]
    info = pd.DataFrame([read_patient_info(ROOT, p) for p in x["patient_id"]])
    avail += [{"Source": "patient_info_files/*.json (data.read_patient_info)", "Column": c,
               "Non-missing in ISPY2 (n)": int(info[c].notna().sum()), "Distinct values": int(info[c].astype(str).nunique())}
              for c in info.columns]
    return groups, pd.DataFrame(mapping_rows), pd.DataFrame(avail)


# --------------------------------------------------------------------------- metrics
def auc_good(y_bad: np.ndarray, s: np.ndarray) -> float:
    """AUC of S for good (positive) vs bad, via ranks; NaN unless both classes are present."""
    good = y_bad == 0
    n_pos, n_neg = int(good.sum()), int((~good).sum())
    if n_pos == 0 or n_neg == 0:
        return math.nan
    r = stats.rankdata(s)
    return float((r[good].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def per_seed_group_metrics(dec: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    d = dec[dec["t"].notna()].merge(groups, on="patient_id", how="left")
    if d[list(VARIABLES)].isna().any().any():
        raise SystemExit("some test patients have no metadata row")
    rows = []
    for var in VARIABLES:
        for (rule, seed, level), g in d.groupby(["rule", "seed", var], sort=False):
            y, acc, s = g["bad"].to_numpy(), g["accept"].to_numpy() == 1, g["S"].to_numpy()
            n_bad, n_good = int((y == 1).sum()), int((y == 0).sum())
            bad_acc, good_rej, n_acc = int((acc & (y == 1)).sum()), int((~acc & (y == 0)).sum()), int(acc.sum())
            rows.append({"rule": rule, "seed": seed, "variable": var, "level": level, "n": len(g), "n_bad": n_bad,
                         "n_good": n_good, "bad_accepted": bad_acc, "good_rejected": good_rej, "n_accepted": n_acc,
                         "type1": bad_acc / n_bad if n_bad else math.nan,
                         "type2": good_rej / n_good if n_good else math.nan,
                         "bad_among_accepted": bad_acc / n_acc if n_acc else math.nan, "auc": auc_good(y, s)})
    return pd.DataFrame(rows)


def q(x, p):
    x = pd.Series(x).dropna()
    return float(np.percentile(x, p)) if len(x) else math.nan


def patient_acceptance(dec: pd.DataFrame) -> pd.DataFrame:
    """Per rule and BAD patient: share of the seeds (with that patient in ISPY2 test) where the
    mask was accepted. Seeds reuse the same patients, so patient-level resampling gives honest CIs."""
    b = dec[dec["t"].notna() & (dec.bad == 1)]
    return b.groupby(["rule", "patient_id"]).accept.agg(acc_rate="mean", appearances="size").reset_index()


def patient_bootstrap_ci(rates: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    if len(rates) == 0:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    means = rates[rng.integers(0, len(rates), (n_boot, len(rates)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def aggregate(pg: pd.DataFrame, dec: pd.DataFrame, groups: pd.DataFrame, n_seeds: int) -> pd.DataFrame:
    """Per rule x variable x level, over seeds. Includes the share of seeds expected above alpha
    if the level had the rule's overall (pooled) Type 1, given its per-seed bad counts, and a
    patient-level Type 1 (mean per-patient acceptance rate) with a patient-bootstrap 95% CI."""
    d = dec[dec["t"].notna()].assign(acc_bad=lambda z: (z.accept == 1) & (z.bad == 1))
    overall = d.groupby("rule").apply(lambda z: z.acc_bad.sum() / (z.bad == 1).sum(), include_groups=False)
    # each seed's overall Type 1 on ISPY2 test: carries the seed-to-seed variation of the threshold
    seed_t1 = d.groupby(["rule", "seed"]).apply(lambda z: z.acc_bad.sum() / (z.bad == 1).sum(), include_groups=False)
    pa = patient_acceptance(dec).merge(groups, on="patient_id", how="left")
    rows = []
    for (rule, var, level), g in pg.groupby(["rule", "variable", "level"], sort=False):
        withbad = g[g.n_bad > 0]
        p = float(overall[rule])
        ps = seed_t1.loc[rule].reindex(withbad.seed).to_numpy()
        expected = (float(np.mean(stats.binom.sf(np.floor(REF_ALPHA * withbad.n_bad.to_numpy() + 1e-12),
                                                  withbad.n_bad.to_numpy(), ps)))
                    if len(withbad) else math.nan)
        rates = pa[(pa.rule == rule) & (pa[var] == level)].acc_rate.to_numpy()
        lo, hi = patient_bootstrap_ci(rates)
        rows.append({
            "Rule": rule, "Variable": var, "Level": level, "Seeds with level in test (n)": len(g),
            "Distinct bad patients (n)": len(rates),
            "Mean test patients per seed": g.n.sum() / n_seeds, "Mean bad per seed": g.n_bad.sum() / n_seeds,
            "Mean good per seed": g.n_good.sum() / n_seeds,
            "Patient-level Type 1 (mean acceptance of bad patients)": rates.mean() if len(rates) else math.nan,
            "Patient-level Type 1 CI low (bootstrap)": lo, "Patient-level Type 1 CI high (bootstrap)": hi,
            "Pooled Type 1 (all seeds)": withbad.bad_accepted.sum() / withbad.n_bad.sum() if len(withbad) else math.nan,
            "Mean Type 1": g.type1.mean(), "P5 Type 1": q(g.type1, 5), "P95 Type 1": q(g.type1, 95),
            "Share of seeds with Type 1 > alpha": (withbad.type1 > REF_ALPHA).mean() if len(withbad) else math.nan,
            "Expected share if level had the seed's overall Type 1": expected,
            "Mean Type 2": g.type2.mean(), "P5 Type 2": q(g.type2, 5), "P95 Type 2": q(g.type2, 95),
            "Mean bad among accepted": g.bad_among_accepted.mean(),
            "P5 bad among accepted": q(g.bad_among_accepted, 5), "P95 bad among accepted": q(g.bad_among_accepted, 95),
            "Seeds with AUC defined (n)": int(g.auc.notna().sum()), "Mean AUC": g.auc.mean(),
            "P5 AUC": q(g.auc, 5), "P95 AUC": q(g.auc, 95), "Overall pooled Type 1 (rule)": p})
    return pd.DataFrame(rows)


def bad_rate_table(lab: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rule in RULES:
        for var in VARIABLES:
            for level, g in lab.groupby(var, sort=False):
                y = g[rule].dropna().astype(int)
                lo, hi = wilson(int(y.sum()), len(y))
                rows.append({"Rule": rule, "Variable": var, "Level": level, "Patients (n)": len(y),
                             "Bad (n)": int(y.sum()), "Bad rate": y.mean() if len(y) else math.nan,
                             "CI low": lo, "CI high": hi, "Overall bad rate (ISPY2)": lab[rule].mean()})
    return pd.DataFrame(rows)


def certifiable_table(br: pd.DataFrame) -> pd.DataFrame:
    out = br[["Rule", "Variable", "Level", "Patients (n)", "Bad (n)"]].copy()
    out[f"Expected bad in {CALIB_FRACTION:.0%} calibration split"] = CALIB_FRACTION * out["Bad (n)"]
    for a, d in NMIN_SETTINGS:
        nm = n_min(a, d)
        out[f"n_min (alpha={a}, delta={d})"] = nm
        out[f"Certifiable alone (alpha={a}, delta={d})"] = np.where(
            out[f"Expected bad in {CALIB_FRACTION:.0%} calibration split"] >= nm, "yes", "NO")
    return out


# --------------------------------------------------------------------------- figures
def level_order(df: pd.DataFrame) -> list[tuple[str, str]]:
    order = []
    for var in VARIABLES:
        levels = df[df.Variable == var].Level.tolist()
        levels = sorted([lv for lv in levels if lv != UNKNOWN]) + ([UNKNOWN] if UNKNOWN in levels else [])
        if var == "age_group":
            ranks = {"<40": 0, "40-49": 1, "50-59": 2, "60-69": 3, ">=70": 4, UNKNOWN: 5}
            levels = sorted(levels, key=lambda lv: ranks.get(lv, 9))
        order += [(var, lv) for lv in levels]
    return order


def forest(df: pd.DataFrame, value: str, lo: str, hi: str, xlabel: str, title: str, path: Path, files: list,
           vlines: list[tuple[float, str, str]], annot: str, annot_fmt: str, xlim=(0, 1)) -> None:
    order = level_order(df)
    idx = df.set_index(["Variable", "Level"])
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(order) + 2))
    ys = np.arange(len(order))[::-1]
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    var_color = {v: colors[i % 10] for i, v in enumerate(VARIABLES)}
    for y, (var, lv) in zip(ys, order):
        r = idx.loc[(var, lv)]
        v, l, h = r[value], r[lo], r[hi]
        if not np.isnan(v):
            ax.errorbar(v, y, xerr=[[max(v - l, 0)], [max(h - v, 0)]], fmt="o", color=var_color[var], capsize=3, ms=5)
        ax.text(xlim[1] * 1.01, y, annot_fmt.format(r[annot]), va="center", fontsize=7)
    for x, style, label in vlines:
        ax.axvline(x, color="k", ls=style, lw=1, label=label)
    ax.set_yticks(ys, [f"{var}: {lv}" for var, lv in order], fontsize=7)
    ax.set(xlabel=xlabel, xlim=xlim, title=title)
    ax.title.set_fontsize(9)
    if vlines:
        ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    files.append(path)


# --------------------------------------------------------------------------- review
def write_readme(n_seeds: int, n_patients: int, files: list[Path]) -> None:
    text = f"""# Subgroup review — subgroups.py

Data: {n_patients} ISPY2 patients (labels.csv, exclude == 0) with metadata from
clinical_and_imaging_info.xlsx; audit decisions from run_audit.py (outputs/audit/test_decisions.csv):
{n_seeds} seeds, umbrella threshold at alpha = {REF_ALPHA}, delta = {REF_DELTA}, fitted and calibrated
on each seed's ISPY2 train / calibration split; metrics on that seed's ISPY2-test patients.
Metadata is used for analysis only, never as scorer features. Missing values -> level "unknown".
Small levels have few bad masks per seed, so their per-seed Type 1 is very noisy: compare
"Share of seeds with Type 1 > alpha" with "Expected share if level had the seed's overall Type 1".

## subgroups_review.xlsx
| Sheet | How it was made | What to check |
|---|---|---|
| metadata | Variables used, mapping, levels with counts, missing counts; below: every available metadata column (xlsx and patient JSON) | Mapping is right; how much is unknown (breast density is missing for all ISPY2) |
| bad_rate | Bad-mask rate per rule x variable x level on all ISPY2 patients, Wilson CI | Levels whose CI excludes the overall rate (segmentation-model bias) |
| audit_by_group | Per rule x variable x level over seeds: patient-level Type 1 (mean acceptance rate of the level's bad patients over the seeds they were in test) with a patient-bootstrap 95% CI (honest, because seeds reuse patients); pooled and mean Type 1 (P5-P95), share of seeds with Type 1 > alpha and the share expected from noise alone, Type 2, bad among accepted, AUC, mean counts per seed | Red = mean Type 1 > alpha or share > {SHARE_FLAG} (the requested flags; noisy for small levels). Judge with the patient-level CI vs alpha and vs the overall Type 1, and with share vs its noise expectation |
| certifiable | Expected bad masks of the level in a {CALIB_FRACTION:.0%} calibration split vs n_min ({', '.join(f'alpha={a}, delta={d}: {n_min(a, d)}' for a, d in NMIN_SETTINGS)}) | Red = level cannot be certified on its own |

## Figures (one per rule)
| File | How it was made | What to check |
|---|---|---|
| forest_type1_<rule>.png | Mean Type 1 per level, bar = P5-P95 over seeds; dashed = alpha, dotted = overall pooled Type 1; mean bad per seed on the right | Levels whose mean sits above alpha |
| bad_rate_by_group_<rule>.png | Bad-mask rate per level with Wilson CI; dotted = overall rate | Groups the segmentation model fails more often |
| type2_by_group_<rule>.png | Mean Type 2 per level, P5-P95 | Groups that lose more good masks |
| auc_by_group_<rule>.png | Mean AUC per level, P5-P95 (seeds with both classes only) | Groups where the scorer separates good/bad poorly |
"""
    path = REVIEW_DIR / "README.md"
    path.write_text(text)
    files.append(path)


def main() -> None:
    from labels import ORANGE, RED, autosize, write_sheet

    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    groups, mapping, avail = load_groups()
    lab = pd.read_csv(LABELS_CSV)
    lab = lab[(lab.collection == SITE) & (lab.exclude == 0)][["patient_id", *RULES]].merge(groups, on="patient_id",
                                                                                         how="left")
    if lab[list(VARIABLES)].isna().any().any():
        raise SystemExit("some ISPY2 labelled patients have no xlsx row")
    groups.to_csv(OUT_DIR / "group_map.csv", index=False)

    dec = pd.read_csv(DECISIONS_CSV)
    n_seeds = dec.seed.nunique()
    n_uncert = int(dec.groupby(["seed", "rule"]).t.first().isna().sum())
    print(f"ISPY2 patients: {len(lab)}; seeds: {n_seeds}; (seed, rule) pairs without a certified t: {n_uncert}")
    pg = per_seed_group_metrics(dec, groups)
    pg.to_csv(OUT_DIR / "per_seed_groups.csv", index=False)
    agg = aggregate(pg, dec, groups, n_seeds)
    br = bad_rate_table(lab)
    cert = certifiable_table(br)

    files: list[Path] = []
    xlsx = REVIEW_DIR / "subgroups_review.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
        r = write_sheet(w, "metadata", mapping, [(mapping["Mapped to 'unknown' (n)"] == mapping["Patients (n)"], None, ORANGE)],
                        title="Variables used (ISPY2); orange = entirely unknown")
        write_sheet(w, "metadata", avail, startrow=r, title="Available metadata columns")
        write_sheet(w, "bad_rate", br.round(4))
        flag = (agg["Mean Type 1"] > REF_ALPHA) | (agg["Share of seeds with Type 1 > alpha"] > SHARE_FLAG)
        write_sheet(w, "audit_by_group", agg.round(4), [(flag, None, RED)],
                    title=f"Umbrella alpha = {REF_ALPHA}, delta = {REF_DELTA}; ISPY2-test patients over {n_seeds} seeds")
        cflag = cert[[c for c in cert.columns if c.startswith("Certifiable")]].eq("NO")
        write_sheet(w, "certifiable", cert.round(1), [(cflag[c], [c], RED) for c in cflag.columns])
        autosize(w)
    files.append(xlsx)

    for rule in RULES:
        a = agg[agg.Rule == rule]
        p = float(a["Overall pooled Type 1 (rule)"].iloc[0])
        forest(a, "Mean Type 1", "P5 Type 1", "P95 Type 1", "Type 1 (share of bad masks accepted)",
               f"Type 1 by group, {RULE_LABELS[rule]}: mean over {n_seeds} seeds, bar = P5-P95 (right: mean bad per seed)",
               REVIEW_DIR / f"forest_type1_{rule}.png", files,
               [(REF_ALPHA, "--", f"α = {REF_ALPHA}"), (p, ":", f"overall pooled Type 1 = {p:.3f}")],
               "Mean bad per seed", "{:.1f}", xlim=(0, 0.6))
        b = br[br.Rule == rule]
        forest(b, "Bad rate", "CI low", "CI high", "bad-mask rate (95% Wilson CI)",
               f"Bad-mask rate by group, {RULE_LABELS[rule]}, all ISPY2 patients (right: n patients)",
               REVIEW_DIR / f"bad_rate_by_group_{rule}.png", files,
               [(float(b["Overall bad rate (ISPY2)"].iloc[0]), ":", "overall ISPY2 rate")], "Patients (n)", "{:.0f}")
        forest(a, "Mean Type 2", "P5 Type 2", "P95 Type 2", "Type 2 (share of good masks rejected)",
               f"Type 2 by group, {RULE_LABELS[rule]}: mean over {n_seeds} seeds, bar = P5-P95 (right: mean good per seed)",
               REVIEW_DIR / f"type2_by_group_{rule}.png", files, [], "Mean good per seed", "{:.1f}")
        forest(a, "Mean AUC", "P5 AUC", "P95 AUC", "AUC of S (good vs bad)",
               f"AUC by group, {RULE_LABELS[rule]}: mean over seeds with both classes, bar = P5-P95 (right: seeds used)",
               REVIEW_DIR / f"auc_by_group_{rule}.png", files, [(0.5, ":", "chance")], "Seeds with AUC defined (n)", "{:.0f}")
    write_readme(n_seeds, len(lab), files)

    pd.set_option("display.width", 250)
    print("\nMetadata mapping:")
    print(mapping[["Variable", "Levels (n patients)", "Raw missing (n)", "Mapped to 'unknown' (n)"]].to_string(index=False))
    show = agg[["Rule", "Variable", "Level", "Distinct bad patients (n)", "Mean bad per seed",
                "Patient-level Type 1 (mean acceptance of bad patients)", "Patient-level Type 1 CI low (bootstrap)",
                "Patient-level Type 1 CI high (bootstrap)", "Mean Type 1",
                "P95 Type 1", "Share of seeds with Type 1 > alpha", "Expected share if level had the seed's overall Type 1",
                "Mean Type 2", "Mean AUC"]]
    print(f"\nAudit by group (flagged: mean Type 1 > {REF_ALPHA} or share > {SHARE_FLAG}):")
    print(show[flag.to_numpy()].round(3).to_string(index=False))
    print("\nNot certifiable alone:")
    print(cert[cflag.any(axis=1)].round(1).to_string(index=False))
    print("\nReview files:")
    for f in files:
        print(f"  {f}")


if __name__ == "__main__":
    main()
