"""Mask-quality scorer: S(x) = P(good mask) from the 20 features of features.py.

Library use:
    from scorer import load_data, fit, score, save, load
    model = fit(train_df, "bad_dice")      # label_col: 1 = bad mask
    S = score(model, df)                   # P(good mask); accept a mask if S > t

Review run:
    python scorer.py --review [--seed 0]

For each label rule (bad_dice, bad_hd95, bad_rad): split ISPY2 60/20/20 (splits.py), fit on
train, score every case (all ISPY2 splits and the shift sites DUKE, ISPY1, NACT).
Writes outputs/scorer/{scores.csv, splits.csv, models/} and outputs/scorer/review/.

Pipeline: median imputer -> StandardScaler -> LogisticRegression(max_iter=1000). No PCA, and
predict() is never used: only the continuous score.

Other classifiers (scorers.py, docs/experiments/09_scorers.md): fit(..., scorer=NAME) with NAME in
SCORERS swaps only the last step; same imputer and scaler, fixed settings, no tuning.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import BaseEstimator, ClassifierMixin  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.mixture import GaussianMixture  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

from config import OUTPUT_DIR  # noqa: E402
from features import FEATURE_NAMES  # noqa: E402
from labels import ORANGE, RED, autosize, write_sheet  # noqa: E402
from splits import SHIFT_SITES, TRAIN_SITE, split_column, split_ispy2  # noqa: E402

FEATURES_CSV = OUTPUT_DIR / "features.csv"
LABELS_CSV = OUTPUT_DIR / "labels" / "labels.csv"
OUT_DIR = OUTPUT_DIR / "scorer"
REVIEW_DIR = OUT_DIR / "review"
OLD_MODEL_PY = Path(__file__).resolve().parent / "scripts" / "model.py"
OLD_METRICS_CSV = OUTPUT_DIR / "model" / "metrics.csv"

RULES = {"bad_dice": "Dice rule", "bad_hd95": "HD95 rule", "bad_rad": "Radiologist rule"}
RULE_COLORS = {"bad_dice": "#1f77b4", "bad_hd95": "#ff7f0e", "bad_rad": "#2ca02c"}
GOOD_COLOR, BAD_COLOR = "#1f77b4", "#d62728"
GROUPS = [f"{TRAIN_SITE} train", f"{TRAIN_SITE} calibration", f"{TRAIN_SITE} test", *SHIFT_SITES]
SITE_GROUPS = [f"{TRAIN_SITE} test", *SHIFT_SITES]
SHIFT_DROP_FLAG = 0.05   # flag a shift-site AUC this far below the rule's ISPY2 test AUC
EQUIV_TOL = 0.005        # max |AUC difference| for the PCA-vs-no-PCA equivalence check
DPI = 150


# --------------------------------------------------------------------------- library
def load_data(features_csv: Path = FEATURES_CSV, labels_csv: Path = LABELS_CSV) -> tuple[pd.DataFrame, dict]:
    """Join features and labels on patient_id and drop excluded cases (exclude == 1)."""
    feats = pd.read_csv(features_csv)
    labels = pd.read_csv(labels_csv)
    missing = [c for c in FEATURE_NAMES if c not in feats.columns]
    if missing:
        raise SystemExit(f"{features_csv} is missing feature columns: {missing}")
    df = feats[["patient_id", *FEATURE_NAMES]].merge(labels, on="patient_id", how="inner")
    info = {
        "features rows": len(feats), "labels rows": len(labels), "joined rows": len(df),
        "labels without features": sorted(set(labels["patient_id"]) - set(feats["patient_id"])),
        "features without labels": sorted(set(feats["patient_id"]) - set(labels["patient_id"])),
        "excluded (exclude == 1)": sorted(df.loc[df["exclude"] == 1, "patient_id"]),
    }
    df = df[df["exclude"] == 0].reset_index(drop=True)
    info["rows used"] = len(df)
    return df, info


SCORER_SEED = 0
SCORERS = ("logistic", "xgboost", "svm", "random_forest", "gmm")
GMM_MAX_COMPONENTS = 5


class GMMBayes(BaseEstimator, ClassifierMixin):
    """One GaussianMixture per class (full covariance, 1..max_components chosen by BIC on that
    class's training rows); P(class | x) by Bayes' rule with the training class shares."""

    def __init__(self, max_components: int = GMM_MAX_COMPONENTS, random_state: int = SCORER_SEED):
        self.max_components = max_components
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        self.classes_ = np.unique(y)
        self.mixtures_, self.n_components_, self.log_prior_ = [], [], []
        for c in self.classes_:
            xc = X[y == c]
            best = None
            for k in range(1, min(self.max_components, len(xc)) + 1):
                g = GaussianMixture(k, covariance_type="full", random_state=self.random_state).fit(xc)
                bic = g.bic(xc)
                if best is None or bic < best[0]:
                    best = (bic, g)
            self.mixtures_.append(best[1])
            self.n_components_.append(best[1].n_components)
            self.log_prior_.append(np.log(len(xc) / len(X)))
        return self

    def predict_proba(self, X):
        X = np.asarray(X, float)
        ll = np.column_stack([g.score_samples(X) + lp for g, lp in zip(self.mixtures_, self.log_prior_)])
        ll -= ll.max(axis=1, keepdims=True)
        p = np.exp(ll)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):  # required by ClassifierMixin; never used for decisions
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def build_classifier(scorer: str = "logistic"):
    if scorer == "logistic":
        return LogisticRegression(max_iter=1000)
    if scorer == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(random_state=SCORER_SEED, n_jobs=1)   # n_jobs: speed only
    if scorer == "svm":
        return SVC(kernel="rbf", probability=True, random_state=SCORER_SEED)
    if scorer == "random_forest":
        return RandomForestClassifier(n_estimators=500, random_state=SCORER_SEED, n_jobs=1)
    if scorer == "gmm":
        return GMMBayes()
    raise ValueError(f"unknown scorer {scorer!r}; expected one of {SCORERS}")


def build_model(scorer: str = "logistic") -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),   # features are NaN for empty masks
        ("scale", StandardScaler()),
        ("clf", build_classifier(scorer)),
    ])


def fit(train_df: pd.DataFrame, label_col: str, scorer: str = "logistic") -> Pipeline:
    """Fit on rows with a non-missing label; label_col is 1 = bad mask, 0 = good mask."""
    d = train_df.dropna(subset=[label_col])
    return build_model(scorer).fit(d[FEATURE_NAMES], d[label_col].astype(int))


def score(model: Pipeline, df: pd.DataFrame) -> np.ndarray:
    """S = P(good mask) = 1 - P(bad). High S = good; accept a mask if S > t."""
    classes = list(model.classes_)
    if set(classes) != {0, 1}:
        raise ValueError(f"expected classes {{0, 1}}, got {classes}")
    return 1.0 - model.predict_proba(df[FEATURE_NAMES])[:, classes.index(1)]


def save(model: Pipeline, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load(path: Path) -> Pipeline:
    return joblib.load(path)


def standardized_coefficients(model: Pipeline) -> pd.Series:
    """Coefficient per standardized feature; positive = pushes towards 'bad' (label 1)."""
    clf = model.named_steps["clf"]
    coef = clf.coef_[0] if list(clf.classes_).index(1) == 1 else -clf.coef_[0]
    return pd.Series(coef, index=FEATURE_NAMES)


def auc_good(y_bad: np.ndarray, s: np.ndarray) -> float:
    """AUC of S for separating good (positive) from bad masks; equals the AUC of P(bad) for bad."""
    y_bad = np.asarray(y_bad, dtype=int)
    return float(roc_auc_score(1 - y_bad, s)) if 0 < y_bad.sum() < len(y_bad) else float("nan")


# --------------------------------------------------------------------------- review: checks
def group_mask(df: pd.DataFrame, rule: str, group: str) -> pd.Series:
    if group.startswith(TRAIN_SITE + " "):
        return df[f"split_{rule}"] == group.split(" ", 1)[1]
    return df["collection"] == group


def equivalence_check(own_test_auc: float, seed: int) -> pd.DataFrame:
    """Old model.py (PCA with all 20 components) vs this scorer, for the Dice rule.

    Rebuilds model.py's exact split (its row order and train_test_split calls), refits both
    pipelines on its train set, and compares ISPY2 test AUCs.
    """
    spec = importlib.util.spec_from_file_location("old_model", OLD_MODEL_PY)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)

    old_df = old.load_table(FEATURES_CSV, OUTPUT_DIR / "dice_scores.csv", 0.9)
    X, y = old_df[FEATURE_NAMES], old_df["y"].to_numpy()
    p_idx = old_df.index[old_df["collection"] == TRAIN_SITE].to_numpy()
    tr, rest = train_test_split(p_idx, test_size=0.4, stratify=y[p_idx], random_state=seed)
    _, te = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=seed)

    old_pipe = old.build_pipeline(len(FEATURE_NAMES), seed).fit(X.loc[tr], y[tr])
    auc_old_refit = float(roc_auc_score(y[te], old_pipe.predict_proba(X.loc[te])[:, 1]))
    auc_new_old_split = auc_good(y[te], score(fit(old_df.loc[tr], "y"), old_df.loc[te]))

    reference = float("nan")
    if OLD_METRICS_CSV.exists():
        m = pd.read_csv(OLD_METRICS_CSV, index_col=0)
        reference = float(m.loc[f"{TRAIN_SITE} test", "auc"])

    lab =pd.read_csv(LABELS_CSV)[["patient_id", "bad_dice"]]
    agree = old_df[["patient_id", "y"]].merge(lab, on="patient_id")
    n_label_diff = int((agree["y"] != agree["bad_dice"]).sum())

    rows = [
        ("Reference: old model.py ISPY2 test AUC (outputs/model/metrics.csv)", reference, "", ""),
        ("Old pipeline (PCA, 20 components) refit now on model.py's split", auc_old_refit,
         round(auc_old_refit - reference, 4), "PASS" if abs(auc_old_refit - reference) < 1e-3 else "CHECK"),
        ("New scorer (no PCA) on model.py's split", auc_new_old_split,
         round(auc_new_old_split - auc_old_refit, 4),
         "PASS" if abs(auc_new_old_split - auc_old_refit) < EQUIV_TOL else "FAIL"),
        ("New scorer on the new split (splits.py, seed %d)" % seed, own_test_auc,
         round(own_test_auc - reference, 4), "info: different test patients"),
        ("old y (Dice < 0.9 from dice_scores.csv) vs labels.csv bad_dice: differing cases (n)",
         n_label_diff, "", "PASS" if n_label_diff == 0 else "CHECK"),
    ]
    return pd.DataFrame(rows, columns=["Check", "Value", "Difference", "Result"])


# --------------------------------------------------------------------------- review: figures
def savefig(fig, name: str, files: list[Path]) -> None:
    path = REVIEW_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    files.append(path)


def fig_roc(df: pd.DataFrame, files) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for rule, name in RULES.items():
        m = group_mask(df, rule, f"{TRAIN_SITE} test") & df[rule].notna()
        y, s = df.loc[m, rule].astype(int).to_numpy(), df.loc[m, f"S_{rule}"].to_numpy()
        fpr, tpr, _ = roc_curve(1 - y, s)
        ax.plot(fpr, tpr, lw=2, color=RULE_COLORS[rule],
                label=f"{name}: AUC {auc_good(y, s):.3f} (good {int((y == 0).sum())}, bad {int(y.sum())})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set(xlabel="bad masks accepted (fraction)", ylabel="good masks accepted (fraction)",
           xlim=(0, 1), ylim=(0, 1.01), title=f"ROC on {TRAIN_SITE} test, S = P(good), accept if S > t")
    ax.legend(loc="lower right", fontsize=8)
    savefig(fig, "roc_ispy2_test.png", files)


def fig_auc_by_site(summary: pd.DataFrame, files) -> None:
    x = np.arange(len(SITE_GROUPS))
    width = 0.8 / len(RULES)
    fig, ax = plt.subplots(figsize=(9, 5))
    for k, (rule, name) in enumerate(RULES.items()):
        s = summary[summary["Rule"] == name].set_index("Group")
        bars = ax.bar(x - 0.4 + width * (k + 0.5), [s.loc[g, "AUC"] for g in SITE_GROUPS], width,
                      color=RULE_COLORS[rule], label=name)
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=1)
    n = summary[summary["Rule"] == list(RULES.values())[0]].set_index("Group")
    ax.set_xticks(x, [f"{g}\n(n={int(n.loc[g, 'Good (n)'] + n.loc[g, 'Bad (n)'])})" for g in SITE_GROUPS])
    ax.axhline(0.5, color="gray", ls="--", lw=1)
    ax.set(ylabel="AUC (S separating good from bad)", xlabel="site", ylim=(0, 1.05),
           title=f"Scorer AUC by site (trained on {TRAIN_SITE} train only)")
    ax.legend(fontsize=8, loc="lower right")
    savefig(fig, "auc_by_site.png", files)


def fig_score_hist(df: pd.DataFrame, rule: str, files) -> None:
    fig, axes = plt.subplots(1, len(SITE_GROUPS), figsize=(4.2 * len(SITE_GROUPS), 3.8), sharex=True)
    bins = np.linspace(0, 1, 26)
    for ax, group in zip(axes, SITE_GROUPS):
        m = group_mask(df, rule, group) & df[rule].notna()
        y, s = df.loc[m, rule].astype(int), df.loc[m, f"S_{rule}"]
        ax.hist(s[y == 0], bins=bins, alpha=0.6, color=GOOD_COLOR, label=f"good (n={(y == 0).sum()})")
        ax.hist(s[y == 1], bins=bins, alpha=0.6, color=BAD_COLOR, label=f"bad (n={(y == 1).sum()})")
        ax.set(title=f"{group}: AUC {auc_good(y.to_numpy(), s.to_numpy()):.3f}",
               xlabel="S = P(good mask)", ylabel="masks (n)")
        ax.legend(fontsize=8)
    fig.suptitle(f"Score distribution, {RULES[rule]} ({rule})")
    savefig(fig, f"score_hist_{rule}.png", files)


def fig_coefficients(coefs: pd.DataFrame, files) -> None:
    fig, axes = plt.subplots(1, len(RULES), figsize=(5.5 * len(RULES), 7))
    for ax, (rule, name) in zip(axes, RULES.items()):
        c = coefs[rule].reindex(coefs[rule].abs().sort_values().index)
        ax.barh(c.index, c.values, color=[BAD_COLOR if v > 0 else GOOD_COLOR for v in c.values])
        ax.axvline(0, color="k", lw=0.8)
        ax.set(title=name, xlabel="standardized coefficient\n(+ pushes towards bad, − towards good)")
        ax.tick_params(axis="y", labelsize=8)
    fig.suptitle(f"Logistic-regression coefficients (standardized features, {TRAIN_SITE} train)")
    savefig(fig, "coefficients.png", files)


# --------------------------------------------------------------------------- review: README
def write_readme(seed: int, info: dict, files: list[Path]) -> None:
    text = f"""# Scorer review — scorer.py --review

Settings: seed {seed}; label rules {', '.join(RULES)} (from outputs/labels/labels.csv, see
docs/experiments/01_labels.md); features = the 20 columns of outputs/features.csv.
Model: median imputer -> StandardScaler -> LogisticRegression(max_iter=1000), fitted on
{TRAIN_SITE} train only. S = P(good mask); accept if S > t. Rows used: {info['rows used']}
(excluded: {', '.join(info['excluded (exclude == 1)']) or 'none'};
labels without features: {len(info['labels without features'])}).
Each rule has its own {TRAIN_SITE} split (stratified by that rule), so split membership differs by rule.

## scorer_review.xlsx
| Sheet | How it was made | What to check |
|---|---|---|
| summary | AUC of S (good vs bad) and good/bad counts per rule and group; wide AUC table on top | {TRAIN_SITE} train vs test gap (overfitting); orange = shift site more than {SHIFT_DROP_FLAG} below the rule's {TRAIN_SITE} test AUC, red = AUC < 0.5 |
| coefficients | Standardized LR coefficient per feature and rule, sorted by absolute value | Signs make sense (e.g. low Dice-like features push to bad); which features dominate |
| checks | Direction check (mean S good > bad on train) and PCA equivalence vs the old model.py | Every row PASS; red = FAIL/CHECK |
| per_case | patient_id, collection, split per rule, all label columns, S per rule | Spot-check cases |

## Figures
| File | How it was made | What to check |
|---|---|---|
| roc_ispy2_test.png | ROC of S on {TRAIN_SITE} test, one curve per rule (x = bad accepted, y = good accepted) | Which rule the features predict best |
| auc_by_site.png | AUC per site, one bar per rule | AUC drop from {TRAIN_SITE} test to shift sites |
| score_hist_<rule>.png | S histograms for good vs bad masks per site | Overlap of good/bad; how the bad-mask distribution moves on shift sites |
| coefficients.png | Standardized coefficients, one panel per rule | Same as the coefficients sheet |

## Other outputs (outputs/scorer/)
scores.csv (S per rule per case), splits.csv (split per rule per case), models/scorer_<rule>.joblib.
"""
    path = REVIEW_DIR / "README.md"
    path.write_text(text)
    files.append(path)


# --------------------------------------------------------------------------- review run
def review(seed: int) -> None:
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    df, info = load_data()
    print(f"Data: {info['rows used']} rows used "
          f"(features {info['features rows']}, labels {info['labels rows']}, joined {info['joined rows']}; "
          f"excluded {info['excluded (exclude == 1)']}; labels without features: {info['labels without features']})")

    models, coefs, split_sizes = {}, {}, {}
    for rule in RULES:
        splits = split_ispy2(df, rule, seed)
        df[f"split_{rule}"] = split_column(df, splits)
        split_sizes[rule] = {k: len(v) for k, v in splits.items()}
        models[rule] = fit(df[df[f"split_{rule}"] == "train"], rule)
        df[f"S_{rule}"] = score(models[rule], df)
        coefs[rule] = standardized_coefficients(models[rule])
        save(models[rule], OUT_DIR / "models" / f"scorer_{rule}.joblib")
        print(f"{rule}: split sizes {split_sizes[rule]}")
    coefs = pd.DataFrame(coefs)

    # summary
    rows = []
    for rule, name in RULES.items():
        for group in GROUPS:
            m = group_mask(df, rule, group) & df[rule].notna()
            y = df.loc[m, rule].astype(int).to_numpy()
            rows.append({"Rule": name, "Label column": rule, "Group": group, "Good (n)": int((y == 0).sum()),
                         "Bad (n)": int(y.sum()), "AUC": round(auc_good(y, df.loc[m, f"S_{rule}"].to_numpy()), 4)})
    summary = pd.DataFrame(rows)
    auc_wide = summary.pivot(index="Rule", columns="Group", values="AUC").reindex(
        index=list(RULES.values()), columns=GROUPS)

    # checks
    checks = []
    for rule, name in RULES.items():
        tr = df[(df[f"split_{rule}"] == "train") & df[rule].notna()]
        s_good = tr.loc[tr[rule] == 0, f"S_{rule}"].mean()
        s_bad = tr.loc[tr[rule] == 1, f"S_{rule}"].mean()
        checks.append({"Check": f"Direction, {name}: mean S good vs bad on {TRAIN_SITE} train",
                       "Value": f"good {s_good:.3f} > bad {s_bad:.3f}", "Difference": round(s_good - s_bad, 4),
                       "Result": "PASS" if s_good > s_bad else "FAIL"})
    own_auc = float(auc_wide.loc[RULES["bad_dice"], f"{TRAIN_SITE} test"])
    equiv = equivalence_check(own_auc, seed)
    checks = pd.concat([pd.DataFrame(checks), equiv.assign(Value=equiv["Value"].map(
        lambda v: round(v, 4) if isinstance(v, float) else v))], ignore_index=True)

    # per-case table and CSVs
    label_cols = [c for c in df.columns if c.startswith("bad_")]
    per_case = df[["patient_id", "collection", *[f"split_{r}" for r in RULES], *label_cols,
                   *[f"S_{r}" for r in RULES]]]
    per_case.to_csv(OUT_DIR / "scores.csv", index=False)
    per_case[["patient_id", "collection", *[f"split_{r}" for r in RULES]]].to_csv(OUT_DIR / "splits.csv", index=False)
    (OUT_DIR / "run_info.json").write_text(json.dumps({"seed": seed, "split_sizes": split_sizes, **info}, indent=2))

    # workbook
    files: list[Path] = []
    xlsx = REVIEW_DIR / "scorer_review.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
        r = write_sheet(w, "summary", auc_wide.round(4), index=True,
                        title="AUC of S = P(good) per rule and group")
        test_auc = summary.groupby("Rule")["AUC"].transform(
            lambda a: a[summary.loc[a.index, "Group"] == f"{TRAIN_SITE} test"].iloc[0])
        is_shift = summary["Group"].isin(SHIFT_SITES)
        write_sheet(w, "summary", summary, [
            (is_shift & (summary["AUC"] < test_auc - SHIFT_DROP_FLAG), ["AUC"], ORANGE),
            (summary["AUC"] < 0.5, ["AUC"], RED),
        ], startrow=r, title="Per rule and group: counts and AUC")
        r = 0
        for rule, name in RULES.items():
            c = coefs[rule].reindex(coefs[rule].abs().sort_values(ascending=False).index)
            t = pd.DataFrame({"Feature": c.index, "Standardized coefficient (+ = towards bad)": c.round(4).values,
                              "|coefficient|": c.abs().round(4).values})
            r = write_sheet(w, "coefficients", t, startrow=r, title=f"{name} ({rule})")
        write_sheet(w, "checks", checks, [(~checks["Result"].astype(str).str.startswith(("PASS", "info")), None, RED)])
        write_sheet(w, "per_case", per_case.rename(columns={
            "patient_id": "Patient ID", "collection": "Collection",
            **{f"split_{r}": f"Split ({r})" for r in RULES}, **{f"S_{r}": f"S = P(good), {r} (0-1)" for r in RULES},
            **{c: f"{c} (1 = bad)" for c in label_cols}}))
        autosize(w)
    files.append(xlsx)

    # figures
    fig_roc(df, files)
    fig_auc_by_site(summary, files)
    for rule in RULES:
        fig_score_hist(df, rule, files)
    fig_coefficients(coefs, files)
    write_readme(seed, info, files)

    print("\nAUC of S (good vs bad):")
    print(auc_wide.round(3).to_string())
    print("\nChecks:")
    print(checks.to_string(index=False))
    print("\nReview files:")
    for f in files:
        print(f"  {f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--review", action="store_true", help="run the review for all label rules")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not args.review:
        parser.print_help()
        return
    review(args.seed)


if __name__ == "__main__":
    main()
